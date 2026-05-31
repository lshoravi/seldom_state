//! Component-based state machine plugin for Bevy. Fork of `seldom_state` with support for
//! multiple independent machines per entity via a marker type parameter.
//!
//! # Multi-machine pattern
//!
//! Each machine is distinguished by a zero-sized marker type. Because `StateMachine<T>` is
//! generic, Bevy's ECS treats `StateMachine<Movement>` and `StateMachine<Combat>` as separate
//! component types — no runtime cost, full isolation.
//!
//! ```rust,ignore
//! // 1. Define marker types (zero-sized, just for type discrimination).
//! pub struct Movement;
//! pub struct Combat;
//!
//! // 2. Define states as components (SparseSet recommended for frequent transitions).
//! #[derive(Component, Clone, Default)]
//! #[component(storage = "SparseSet")]
//! pub struct Grounded;
//!
//! #[derive(Component, Clone, Default)]
//! #[component(storage = "SparseSet")]
//! pub struct CombatIdle;
//!
//! // 3. Build machines — each returns StateMachine<T> for its marker.
//! fn movement_machine() -> StateMachine<Movement> {
//!     StateMachine::default()
//!         .trans::<Grounded, _>(jump_pressed, Jumping)
//! }
//!
//! fn combat_machine() -> StateMachine<Combat> {
//!     StateMachine::default()
//!         .trans::<CombatIdle, _>(attack_pressed, Attacking)
//! }
//!
//! // 4. Register one plugin per marker type.
//! app.add_plugins(StateMachinePlugin::<Movement>::default().schedule(FixedPreUpdate));
//! app.add_plugins(StateMachinePlugin::<Combat>::default().schedule(FixedPreUpdate));
//!
//! // 5. Spawn with both machines — they run independently.
//! commands.spawn((Grounded, movement_machine(), CombatIdle, combat_machine()));
//! ```

#![warn(missing_docs)]
#![allow(clippy::type_complexity)]

pub mod machine;
pub mod set;
mod state;
pub mod trigger;

use std::marker::PhantomData;

use bevy_ecs::{intern::Interned, schedule::ScheduleLabel};
use prelude::*;

/// Add to your app to use this crate. The type parameter `T` is a marker type that distinguishes
/// different state machines on the same entity.
#[derive(Debug)]
pub struct StateMachinePlugin<T: 'static + Send + Sync> {
    schedule: Interned<dyn ScheduleLabel>,
    _marker: PhantomData<T>,
}

impl<T: 'static + Send + Sync> Default for StateMachinePlugin<T> {
    fn default() -> Self {
        Self {
            schedule: PostUpdate.intern(),
            _marker: PhantomData,
        }
    }
}

impl<T: 'static + Send + Sync> StateMachinePlugin<T> {
    /// Sets the schedule in which `StateMachine<T>`s are updated. Defaults to `PostUpdate`.
    pub fn schedule(mut self, schedule: impl ScheduleLabel) -> Self {
        self.schedule = schedule.intern();
        self
    }
}

impl<T: 'static + Send + Sync> Plugin for StateMachinePlugin<T> {
    fn build(&self, app: &mut App) {
        app.add_plugins(machine::plug::<T>(self.schedule));
        if !app.is_plugin_added::<trigger::TriggerPlugin>() {
            app.add_plugins(trigger::plug(self.schedule));
        }
    }
}

/// Module for convenient imports. Use with `use seldom_state::prelude::*;`.
pub mod prelude {
    pub(crate) use bevy_app::prelude::*;
    pub(crate) use bevy_ecs::prelude::*;

    pub use crate::{
        machine::{StateMachine, Trans},
        state::{AnyState, EntityState, NotState, OneOfState},
        trigger::{always, done, on_message, Done, EntityTrigger, IntoTrigger, Never},
        StateMachinePlugin,
    };
}

const OK: Result = Ok(());

#[derive(Default)]
struct ErrList(Vec<BevyError>);

impl ErrList {
    fn push<T, E: Into<BevyError>>(&mut self, res: Result<T, E>) -> Option<T> {
        match res {
            Ok(t) => Some(t),
            Err(err) => {
                self.0.push(err.into());
                None
            }
        }
    }

    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    fn iter(&self) -> std::slice::Iter<'_, BevyError> {
        self.0.iter()
    }
}

impl From<ErrList> for Result {
    fn from(value: ErrList) -> Self {
        if value.is_empty() {
            OK
        } else {
            Err(value
                .iter()
                .map(BevyError::to_string)
                .collect::<Vec<_>>()
                .join("; ")
                .into())
        }
    }
}

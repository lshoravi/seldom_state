//! Module for the [`StateMachine`] component

use std::{
    any::{type_name, Any, TypeId},
    fmt::Debug,
    marker::PhantomData,
};

use bevy_ecs::{intern::Interned, schedule::ScheduleLabel};

use crate::{
    prelude::*,
    set::StateSet,
    state::OnEvent,
    trigger::{IntoTrigger, TriggerOut},
    ErrList, OK,
};

pub(crate) fn plug<T: 'static + Send + Sync>(
    schedule: Interned<dyn ScheduleLabel>,
) -> impl Fn(&mut App) {
    move |app| {
        app.add_systems(schedule, transition::<T>.in_set(StateSet::Transition));
    }
}

/// Performs a transition. We have a trait for this so we can erase [`TransitionImpl`]'s generics.
trait Transition: Debug + Send + Sync + 'static {
    /// Called before any call to `check`
    fn init(&mut self, world: &mut World);
    /// Checks whether the transition should be taken. `entity` is the entity that contains the
    /// state machine.
    fn check<'a>(
        &'a mut self,
        world: &World,
        entity: Entity,
    ) -> Result<Option<(Box<dyn 'a + FnOnce(&mut World, TypeId) -> Result>, TypeId)>>;
}

/// An edge in the state machine. The type parameters are the [`EntityTrigger`] that causes this
/// transition, the previous state, the function that takes the trigger's output and builds the next
/// state, and the next state itself.
struct TransitionImpl<Trig, Prev, Build, Next>
where
    Trig: EntityTrigger,
    Prev: EntityState,
    Build: System<In = Trans<Prev, <Trig::Out as TriggerOut>::Ok>, Out = Next>,
    Next: Component + EntityState,
{
    trigger: Trig,
    builder: Build,
    phantom: PhantomData<Prev>,
}

impl<Trig, Prev, Build, Next> Debug for TransitionImpl<Trig, Prev, Build, Next>
where
    Trig: EntityTrigger,
    Prev: EntityState,
    Build: System<In = Trans<Prev, <Trig::Out as TriggerOut>::Ok>, Out = Next>,
    Next: Component + EntityState,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TransitionImpl")
            .field("trigger", &self.trigger.type_id())
            .field("builder", &self.builder.type_id())
            .field("phantom", &self.phantom)
            .finish()
    }
}

impl<Trig, Prev, Build, Next> Transition for TransitionImpl<Trig, Prev, Build, Next>
where
    Trig: EntityTrigger,
    Prev: EntityState,
    Build: System<In = Trans<Prev, <Trig::Out as TriggerOut>::Ok>, Out = Next>,
    Next: Component + EntityState,
{
    fn init(&mut self, world: &mut World) {
        self.trigger.init(world);
        self.builder.initialize(world);
    }

    fn check<'a>(
        &'a mut self,
        world: &World,
        entity: Entity,
    ) -> Result<Option<(Box<dyn 'a + FnOnce(&mut World, TypeId) -> Result>, TypeId)>> {
        Ok(self
            .trigger
            .check(entity, world)?
            .into_result()
            .map(|out| {
                (
                    Box::new(move |world: &mut World, curr: TypeId| {
                        let prev = Prev::remove(entity, world, curr);
                        let next = self
                            .builder
                            .run(TransCtx { prev, out, entity }, world)
                            .map_err(|err| err.to_string())?;
                        world.entity_mut(entity).insert(next);
                        OK
                    }) as Box<dyn 'a + FnOnce(&mut World, TypeId) -> Result>,
                    TypeId::of::<Next>(),
                )
            })
            .ok())
    }
}

impl<Trig, Prev, Build, Next> TransitionImpl<Trig, Prev, Build, Next>
where
    Trig: EntityTrigger,
    Prev: EntityState,
    Build: System<In = Trans<Prev, <Trig::Out as TriggerOut>::Ok>, Out = Next>,
    Next: Component + EntityState,
{
    pub fn new(trigger: Trig, builder: Build) -> Self {
        Self {
            trigger,
            builder,
            phantom: PhantomData,
        }
    }
}

/// Context for a transition
pub struct TransCtx<Prev, Out> {
    /// Previous state
    pub prev: Prev,
    /// Output from the trigger
    pub out: Out,
    /// The entity with this state machine
    pub entity: Entity,
}

/// Context for a transition, usable as a `SystemInput`
pub type Trans<Prev, Out> = In<TransCtx<Prev, Out>>;

/// Information about a state
#[derive(Debug)]
struct StateMetadata {
    name: String,
}

impl StateMetadata {
    fn new<S: EntityState>() -> Self {
        Self {
            name: type_name::<S>().to_string(),
        }
    }
}

type TypeIdMap<V> = std::collections::HashMap<TypeId, V, std::hash::BuildHasherDefault<bevy_ecs::entity::EntityHasher>>;

/// State machine component. The type parameter `T` is a marker type that distinguishes different
/// machines on the same entity — e.g. `StateMachine<Movement>` vs `StateMachine<Combat>`.
///
/// Entities with this component will have components (the states) added
/// and removed based on the transitions that you add. Build one with `StateMachine::default`,
/// `StateMachine::trans`, and other methods.
#[derive(Component)]
pub struct StateMachine<T: 'static + Send + Sync> {
    states: TypeIdMap<StateMetadata>,
    transitions: Vec<(fn(TypeId) -> bool, Box<dyn Transition>)>,
    on_exit: Vec<(fn(TypeId) -> bool, fn(TypeId) -> bool, OnEvent)>,
    on_enter: Vec<(fn(TypeId) -> bool, fn(TypeId) -> bool, OnEvent)>,
    init_transitions: bool,
    log_transitions: bool,
    _marker: PhantomData<T>,
}

impl<T: 'static + Send + Sync> Default for StateMachine<T> {
    fn default() -> Self {
        Self {
            states: TypeIdMap::default(),
            transitions: Vec::new(),
            on_exit: Vec::new(),
            on_enter: Vec::new(),
            init_transitions: true,
            log_transitions: false,
            _marker: PhantomData,
        }
    }
}

impl<T: 'static + Send + Sync> StateMachine<T> {
    /// Registers a state. Only necessary for states not used in any transitions.
    pub fn with_state<S: Clone + Component>(mut self) -> Self {
        self.metadata_mut::<S>();
        self
    }

    /// Adds a transition. When the entity is in the state given as a type parameter, and the
    /// given trigger occurs, it transitions to the state given as a function parameter.
    pub fn trans<S: EntityState, Marker>(
        self,
        trigger: impl IntoTrigger<Marker>,
        state: impl Clone + Component,
    ) -> Self {
        self.trans_builder(trigger, move |_: Trans<S, _>| state.clone())
    }

    fn metadata_mut<S: EntityState>(&mut self) -> &mut StateMetadata {
        self.states
            .entry(TypeId::of::<S>())
            .or_insert(StateMetadata::new::<S>())
    }

    /// Adds a transition builder. When the entity is in `Prev` state and `Trig` occurs, the
    /// builder runs on `Trig::Ok`. If it returns `Some(Next)`, the machine transitions.
    pub fn trans_builder<
        Prev: EntityState,
        Trig: IntoTrigger<TrigMarker>,
        Next: Clone + Component,
        TrigMarker,
        BuildMarker,
    >(
        mut self,
        trigger: Trig,
        builder: impl IntoSystem<
            Trans<Prev, <<Trig::Trigger as EntityTrigger>::Out as TriggerOut>::Ok>,
            Next,
            BuildMarker,
        >,
    ) -> Self {
        self.metadata_mut::<Prev>();
        self.metadata_mut::<Next>();
        let transition = TransitionImpl::<_, Prev, _, _>::new(
            trigger.into_trigger(),
            IntoSystem::into_system(builder),
        );
        self.transitions
            .push((Prev::matches, Box::new(transition) as Box<dyn Transition>));
        self.init_transitions = true;
        self
    }

    /// Adds an on-enter event. Runs when transitioning from `Prev` to `Next`.
    pub fn on_enter_to<Prev: EntityState, Next: EntityState>(
        mut self,
        on_enter: impl 'static + Fn(&mut EntityCommands) + Send + Sync,
    ) -> Self {
        self.on_enter.push((
            Prev::matches,
            Next::matches,
            OnEvent::Entity(Box::new(on_enter)),
        ));
        self
    }

    /// Adds an on-enter event. Runs when transitioning from any state to `Next`.
    pub fn on_enter<Next: EntityState>(
        self,
        on_enter: impl 'static + Fn(&mut EntityCommands) + Send + Sync,
    ) -> Self {
        self.on_enter_to::<AnyState, Next>(on_enter)
    }

    /// Adds an on-exit event. Runs when transitioning from `Prev` to `Next`.
    pub fn on_exit_from<Prev: EntityState, Next: EntityState>(
        mut self,
        on_exit: impl 'static + Fn(&mut EntityCommands) + Send + Sync,
    ) -> Self {
        self.on_exit.push((
            Prev::matches,
            Next::matches,
            OnEvent::Entity(Box::new(on_exit)),
        ));
        self
    }

    /// Adds an on-exit event. Runs when transitioning from `Prev` to any state.
    pub fn on_exit<Prev: EntityState>(
        self,
        on_exit: impl 'static + Fn(&mut EntityCommands) + Send + Sync,
    ) -> Self {
        self.on_exit_from::<Prev, AnyState>(on_exit)
    }

    /// Adds an on-enter command. Runs when transitioning from `Prev` to `Next`.
    pub fn command_on_enter_to<Prev: EntityState, Next: EntityState>(
        mut self,
        command: impl Clone + Command + Sync,
    ) -> Self {
        self.on_enter.push((
            Prev::matches,
            Next::matches,
            OnEvent::Command(Box::new(command)),
        ));
        self
    }

    /// Adds an on-enter command. Runs when transitioning from any state to `Next`.
    pub fn command_on_enter<Next: EntityState>(self, command: impl Clone + Command + Sync) -> Self {
        self.command_on_enter_to::<AnyState, Next>(command)
    }

    /// Adds an on-exit command. Runs when transitioning from `Prev` to `Next`.
    pub fn command_on_exit_from<Prev: EntityState, Next: EntityState>(
        mut self,
        command: impl Clone + Command + Sync,
    ) -> Self {
        self.on_exit.push((
            Prev::matches,
            Next::matches,
            OnEvent::Command(Box::new(command)),
        ));
        self
    }

    /// Adds an on-exit command. Runs when transitioning from `Prev` to any state.
    pub fn command_on_exit<Prev: EntityState>(self, command: impl Clone + Command + Sync) -> Self {
        self.command_on_exit_from::<Prev, AnyState>(command)
    }

    /// Sets whether transitions are logged to the console
    pub fn set_trans_logging(mut self, log_transitions: bool) -> Self {
        self.log_transitions = log_transitions;
        self
    }

    fn init_transitions(&mut self, world: &mut World) {
        if !self.init_transitions {
            return;
        }

        for (_, transition) in &mut self.transitions {
            transition.init(world);
        }

        self.init_transitions = false;
    }

    fn run(&mut self, world: &mut World, entity: Entity) -> Result {
        let mut states = self.states.keys();
        let current = states.find(|&&state| world.entity(entity).contains_type_id(state));

        let Some(&current) = current else {
            return Err(format!("Entity {entity:?} is in no state").into());
        };

        let from = &self.states[&current];
        if let Some(&other) = states.find(|&&state| world.entity(entity).contains_type_id(state)) {
            let state = &from.name;
            let other = &self.states[&other].name;
            return Err(format!("{entity:?} is in multiple states: {state} and {other}").into());
        }

        let Some((trans, next_state)) = self
            .transitions
            .iter_mut()
            .filter(|(matches, _)| matches(current))
            .find_map(|(_, transition)| transition.check(world, entity).transpose())
            .transpose()?
        else {
            return OK;
        };
        let to = &self.states[&next_state];

        for (matches_current, matches_next, event) in &self.on_exit {
            if matches_current(current) && matches_next(next_state) {
                event.trigger(entity, &mut world.commands());
            }
        }

        trans(world, current)?;

        for (matches_current, matches_next, event) in &self.on_enter {
            if matches_current(current) && matches_next(next_state) {
                event.trigger(entity, &mut world.commands());
            }
        }

        if self.log_transitions {
            bevy_log::info!("{entity:?} transitioned from {} to {}", from.name, to.name);
        }

        self.init_transitions = true;

        OK
    }
}

/// Runs all transitions on all entities with `StateMachine<T>`.
pub(crate) fn transition<T: 'static + Send + Sync>(
    world: &mut World,
    machine_query: &mut QueryState<(Entity, &mut StateMachine<T>)>,
) -> Result {
    let mut borrowed_machines: Vec<(Entity, StateMachine<T>)> = machine_query
        .iter_mut(world)
        .map(|(entity, mut machine)| {
            let stub = StateMachine::<T>::default();
            (entity, std::mem::replace(machine.as_mut(), stub))
        })
        .collect();

    for (_, machine) in borrowed_machines.iter_mut() {
        machine.init_transitions(world);
    }

    let mut errs = ErrList::default();

    for &mut (entity, ref mut machine) in &mut borrowed_machines {
        errs.push(machine.run(world, entity));
    }

    for (entity, borrowed_machine) in borrowed_machines {
        let Some(mut machine) = world.get_mut::<StateMachine<T>>(entity) else {
            continue;
        };

        *machine = borrowed_machine;
    }

    errs.into()
}

#[cfg(test)]
mod tests {
    use bevy::prelude::*;

    use super::*;

    struct TestMachine;

    #[derive(Component, Clone)]
    struct StateOne;
    #[derive(Component, Clone)]
    struct StateTwo;
    #[derive(Component, Clone)]
    struct StateThree;

    #[derive(Resource)]
    struct SomeResource;

    fn resource_present(res: Option<Res<SomeResource>>) -> bool {
        res.is_some()
    }

    #[test]
    fn test_sets_initial_state() {
        let mut app = App::new();
        app.add_systems(Update, transition::<TestMachine>);
        let machine = StateMachine::<TestMachine>::default().with_state::<StateOne>();
        let entity = app.world_mut().spawn((machine, StateOne)).id();
        app.update();
        assert!(
            app.world().get::<StateOne>(entity).is_some(),
            "StateMachine should have the initial component"
        );
    }

    #[test]
    fn test_machine() {
        let mut app = App::new();
        app.add_systems(Update, transition::<TestMachine>);

        let machine = StateMachine::<TestMachine>::default()
            .trans::<StateOne, _>(
                Box::new(always.into_trigger()) as Box<dyn EntityTrigger<Out = _>>,
                StateTwo,
            )
            .trans::<StateTwo, _>(resource_present, StateThree);
        let entity = app.world_mut().spawn((machine, StateOne)).id();

        assert!(app.world().get::<StateOne>(entity).is_some());

        app.update();
        assert!(app.world().get::<StateOne>(entity).is_none());
        assert!(app.world().get::<StateTwo>(entity).is_some());

        app.update();
        assert!(app.world().get::<StateTwo>(entity).is_some());
        assert!(app.world().get::<StateThree>(entity).is_none());

        app.world_mut().insert_resource(SomeResource);
        app.update();
        assert!(app.world().get::<StateTwo>(entity).is_none());
        assert!(app.world().get::<StateThree>(entity).is_some());
    }

    #[test]
    fn test_self_transition() {
        let mut app = App::new();
        app.add_systems(Update, transition::<TestMachine>);

        let entity = app
            .world_mut()
            .spawn((
                StateMachine::<TestMachine>::default().trans::<StateOne, _>(always, StateOne),
                StateOne,
            ))
            .id();
        app.update();
        assert!(
            app.world().get::<StateOne>(entity).is_some(),
            "transitioning from a state to itself should work"
        );
    }

    #[test]
    fn test_state_machine() {
        #[derive(Resource, Default)]
        struct Test {
            on_b: bool,
            on_any: bool,
        }

        #[derive(Clone, Debug)]
        struct MyCommand {
            on_any: bool,
        }

        impl Command for MyCommand {
            fn apply(self, world: &mut World) {
                let mut test = world.resource_mut::<Test>();
                if self.on_any {
                    test.on_any = true;
                } else {
                    test.on_b = true;
                }
            }
        }

        #[derive(Component, Clone)]
        struct A;
        #[derive(Component, Clone)]
        struct B;
        #[derive(Component, Clone)]
        struct C;
        #[derive(Component, Clone)]
        struct D;

        let mut app = App::new();
        app.init_resource::<Test>();
        app.add_plugins((MinimalPlugins, StateMachinePlugin::<TestMachine>::default()));
        app.update();

        let machine = StateMachine::<TestMachine>::default()
            .trans::<A, _>(always, B)
            .trans::<B, _>(always, C)
            .trans::<C, _>(always, D)
            .command_on_enter::<B>(MyCommand { on_any: false })
            .command_on_enter::<AnyState>(MyCommand { on_any: true })
            .set_trans_logging(true);

        let id = app.world_mut().spawn((A, machine)).id();
        app.update();
        app.update();
        app.update();
        assert!(app.world().get::<A>(id).is_none());
        assert!(app.world().get::<B>(id).is_none());
        assert!(app.world().get::<C>(id).is_none());
        assert!(app.world().get::<D>(id).is_some());

        let test = app.world().resource::<Test>();
        assert!(test.on_b, "on_b should be true");
        assert!(test.on_any, "on_any should be true");
    }

    #[test]
    fn test_event_matches() {
        #[derive(Component, Default)]
        struct InB;

        #[derive(Component, Clone)]
        struct A;

        #[derive(Component, Clone)]
        struct B1;

        #[derive(Component, Clone)]
        struct B2;

        #[derive(Component, Clone)]
        struct C;

        let mut app = App::new();
        app.add_plugins((MinimalPlugins, StateMachinePlugin::<TestMachine>::default()));
        app.update();

        let machine = StateMachine::<TestMachine>::default()
            .trans::<A, _>(always, B1)
            .trans::<B1, _>(always, B2)
            .trans::<B2, _>(always, C)
            .on_enter_to::<NotState<OneOfState<(B1, B2)>>, OneOfState<(B1, B2)>>(|ec| {
                ec.insert(InB);
            })
            .on_exit_from::<OneOfState<(B1, B2)>, NotState<OneOfState<(B1, B2)>>>(|ec| {
                ec.remove::<InB>();
            })
            .set_trans_logging(true);

        let id = app.world_mut().spawn((A, machine)).id();
        app.update();
        assert!(app.world().get::<InB>(id).is_some());

        app.update();
        assert!(app.world().get::<InB>(id).is_some());

        app.update();
        assert!(app.world().get::<InB>(id).is_none());
    }

    #[test]
    fn test_command_event_matches() {
        #[derive(Resource, Default)]
        struct InBResource;

        #[derive(Clone, Debug)]
        struct InitInBResourceCommand;

        impl Command for InitInBResourceCommand {
            fn apply(self, world: &mut World) {
                world.init_resource::<InBResource>();
            }
        }

        #[derive(Clone, Debug)]
        struct RemoveInBResourceCommand;

        impl Command for RemoveInBResourceCommand {
            fn apply(self, world: &mut World) {
                world.remove_resource::<InBResource>();
            }
        }

        #[derive(Component, Clone)]
        struct A;

        #[derive(Component, Clone)]
        struct B1;

        #[derive(Component, Clone)]
        struct B2;

        #[derive(Component, Clone)]
        struct C;

        let mut app = App::new();
        app.add_plugins((MinimalPlugins, StateMachinePlugin::<TestMachine>::default()));
        app.update();

        let machine = StateMachine::<TestMachine>::default()
            .trans::<A, _>(always, B1)
            .trans::<B1, _>(always, B2)
            .trans::<B2, _>(always, C)
            .command_on_enter_to::<NotState<OneOfState<(B1, B2)>>, OneOfState<(B1, B2)>>(
                InitInBResourceCommand,
            )
            .command_on_exit_from::<OneOfState<(B1, B2)>, NotState<OneOfState<(B1, B2)>>>(
                RemoveInBResourceCommand,
            )
            .set_trans_logging(true);

        app.world_mut().spawn((A, machine));

        app.update();
        assert!(app.world().contains_resource::<InBResource>());

        app.update();
        app.update();
        assert!(!app.world().contains_resource::<InBResource>());
    }

    fn never_fires() -> bool {
        false
    }

    #[test]
    fn test_not_inverts_passing_trigger() {
        let mut app = App::new();
        app.add_systems(Update, transition::<TestMachine>);

        let machine = StateMachine::<TestMachine>::default()
            .trans::<StateOne, _>(always.not(), StateTwo);
        let entity = app.world_mut().spawn((machine, StateOne)).id();

        app.update();
        assert!(app.world().get::<StateOne>(entity).is_some());
        assert!(app.world().get::<StateTwo>(entity).is_none());
    }

    #[test]
    fn test_not_inverts_failing_trigger() {
        let mut app = App::new();
        app.add_systems(Update, transition::<TestMachine>);

        let machine = StateMachine::<TestMachine>::default()
            .trans::<StateOne, _>(never_fires.not(), StateTwo);
        let entity = app.world_mut().spawn((machine, StateOne)).id();

        app.update();
        assert!(app.world().get::<StateOne>(entity).is_none());
        assert!(app.world().get::<StateTwo>(entity).is_some());
    }

    #[test]
    fn test_and_fires_when_both_pass() {
        let mut app = App::new();
        app.add_systems(Update, transition::<TestMachine>);

        let machine = StateMachine::<TestMachine>::default()
            .trans::<StateOne, _>(IntoTrigger::and(always, always), StateTwo);
        let entity = app.world_mut().spawn((machine, StateOne)).id();

        app.update();
        assert!(app.world().get::<StateOne>(entity).is_none());
        assert!(app.world().get::<StateTwo>(entity).is_some());
    }

    #[test]
    fn test_and_does_not_fire_when_first_fails() {
        let mut app = App::new();
        app.add_systems(Update, transition::<TestMachine>);

        let machine = StateMachine::<TestMachine>::default()
            .trans::<StateOne, _>(IntoTrigger::and(never_fires, always), StateTwo);
        let entity = app.world_mut().spawn((machine, StateOne)).id();

        app.update();
        assert!(app.world().get::<StateOne>(entity).is_some());
        assert!(app.world().get::<StateTwo>(entity).is_none());
    }

    #[test]
    fn test_and_does_not_fire_when_second_fails() {
        let mut app = App::new();
        app.add_systems(Update, transition::<TestMachine>);

        let machine = StateMachine::<TestMachine>::default()
            .trans::<StateOne, _>(IntoTrigger::and(always, never_fires), StateTwo);
        let entity = app.world_mut().spawn((machine, StateOne)).id();

        app.update();
        assert!(app.world().get::<StateOne>(entity).is_some());
        assert!(app.world().get::<StateTwo>(entity).is_none());
    }

    #[test]
    fn test_or_fires_when_first_passes() {
        let mut app = App::new();
        app.add_systems(Update, transition::<TestMachine>);

        let machine = StateMachine::<TestMachine>::default()
            .trans::<StateOne, _>(IntoTrigger::or(always, never_fires), StateTwo);
        let entity = app.world_mut().spawn((machine, StateOne)).id();

        app.update();
        assert!(app.world().get::<StateOne>(entity).is_none());
        assert!(app.world().get::<StateTwo>(entity).is_some());
    }

    #[test]
    fn test_or_fires_when_second_passes() {
        let mut app = App::new();
        app.add_systems(Update, transition::<TestMachine>);

        let machine = StateMachine::<TestMachine>::default()
            .trans::<StateOne, _>(IntoTrigger::or(never_fires, always), StateTwo);
        let entity = app.world_mut().spawn((machine, StateOne)).id();

        app.update();
        assert!(app.world().get::<StateOne>(entity).is_none());
        assert!(app.world().get::<StateTwo>(entity).is_some());
    }

    #[test]
    fn test_or_does_not_fire_when_both_fail() {
        let mut app = App::new();
        app.add_systems(Update, transition::<TestMachine>);

        let machine = StateMachine::<TestMachine>::default()
            .trans::<StateOne, _>(IntoTrigger::or(never_fires, never_fires), StateTwo);
        let entity = app.world_mut().spawn((machine, StateOne)).id();

        app.update();
        assert!(app.world().get::<StateOne>(entity).is_some());
        assert!(app.world().get::<StateTwo>(entity).is_none());
    }

    #[test]
    fn test_not_and_chained_combinator() {
        let mut app = App::new();
        app.add_systems(Update, transition::<TestMachine>);

        let machine = StateMachine::<TestMachine>::default()
            .trans::<StateOne, _>(never_fires.not().and(always), StateTwo);
        let entity = app.world_mut().spawn((machine, StateOne)).id();

        app.update();
        assert!(app.world().get::<StateOne>(entity).is_none());
        assert!(app.world().get::<StateTwo>(entity).is_some());
    }

    #[test]
    fn test_not_and_chained_combinator_fails_when_second_fails() {
        let mut app = App::new();
        app.add_systems(Update, transition::<TestMachine>);

        let machine = StateMachine::<TestMachine>::default()
            .trans::<StateOne, _>(never_fires.not().and(never_fires), StateTwo);
        let entity = app.world_mut().spawn((machine, StateOne)).id();

        app.update();
        assert!(app.world().get::<StateOne>(entity).is_some());
        assert!(app.world().get::<StateTwo>(entity).is_none());
    }

    #[test]
    fn test_and_with_resource_trigger() {
        let mut app = App::new();
        app.add_systems(Update, transition::<TestMachine>);

        let machine = StateMachine::<TestMachine>::default()
            .trans::<StateOne, _>(IntoTrigger::and(always, resource_present), StateTwo);
        let entity = app.world_mut().spawn((machine, StateOne)).id();

        app.update();
        assert!(app.world().get::<StateOne>(entity).is_some());

        app.world_mut().insert_resource(SomeResource);
        app.update();
        assert!(app.world().get::<StateOne>(entity).is_none());
        assert!(app.world().get::<StateTwo>(entity).is_some());
    }

    #[test]
    fn test_two_machines_on_one_entity() {
        struct MoveTag;
        struct CombatTag;

        #[derive(Component, Clone)]
        struct Grounded;
        #[derive(Component, Clone)]
        struct Jumping;
        #[derive(Component, Clone)]
        struct CombatIdle;
        #[derive(Component, Clone)]
        struct Attacking;

        let mut app = App::new();
        app.add_systems(
            Update,
            (transition::<MoveTag>, transition::<CombatTag>),
        );

        let move_machine = StateMachine::<MoveTag>::default()
            .trans::<Grounded, _>(always, Jumping);

        let combat_machine = StateMachine::<CombatTag>::default()
            .trans::<CombatIdle, _>(always, Attacking);

        let entity = app
            .world_mut()
            .spawn((Grounded, move_machine, CombatIdle, combat_machine))
            .id();

        app.update();

        assert!(app.world().get::<Grounded>(entity).is_none());
        assert!(app.world().get::<Jumping>(entity).is_some());
        assert!(app.world().get::<CombatIdle>(entity).is_none());
        assert!(app.world().get::<Attacking>(entity).is_some());
    }
}

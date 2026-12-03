from abc import ABC, abstractmethod
from .libs import matrix as mat
from .libs.epp import dejmps_protocol
import numpy as np
import requsim.quantum_objects as quantum_objects
from collections import defaultdict
from warnings import warn
import graphepp as gg
from requsim.libs.aux_functions import apply_m_qubit_map


class Event(ABC):
    """Abstract base class for events.

    Events are scheduled in an EventQueue and resolved at a specific time.
    The resolution is performed by calling the Event.resolve method once.
    Subclasses of Event need to overwrite the Event._main_effect method
    to perform the desired action the event represents. All references
    the _main_effect needs should be provided at initialization.

    Parameters
    ----------
    time : scalar
        The time at which the event will be resolved.
    required_objects : list of QuantumObjects, or None
        Event will only resolve if all of these still exist at `time`.
        Default: None
    priority : int (expected 0...39)
        prioritize events that happen at the same time according to this
        (lower number means being resolved first) Default: 20
    ignore_blocked : bool
        Whether the event should act even on blocked objects. Default: False
    callback_functions : list of callables, or None
        these will be called in order, after the event has been resolved.
        Callbacks can also be added with the add_callback method.
        Default: None

    Attributes
    ----------
    event_queue : EventQueue
        The event is part of this event queue.
        (None until added to an event queue.)
    time
    required_objects
    priority
    ignore_blocked
    callback_functions

    """

    def __init__(
        self,
        time,
        required_objects=None,
        priority=20,
        ignore_blocked=False,
        callback_functions=None,
        *args,
        **kwargs,
    ):
        self.time = time
        if required_objects is None:
            required_objects = []
        self.required_objects = required_objects
        for required_object in self.required_objects:
            assert required_object in required_object.world
            required_object.required_by_events += [self]
        self.priority = priority
        self.ignore_blocked = ignore_blocked
        self.event_queue = None
        self._return_dict = {
            "event": self,
            "event_type": self.type,
            "resolve_successful": True,
        }
        if callback_functions is None:
            callback_functions = []
        self._callback_functions = list(callback_functions)

    @abstractmethod
    def __repr__(self):
        return self.__class__.__name__ + "(time=%s, *args, **kwargs)" % str(self.time)

    @property
    def type(self):
        """Returns the event type.

        Returns
        -------
        str
            The event type.

        """
        return self.__class__.__name__

    def req_objects_exist(self):
        """Check if all required objects still exist in the world.

        Useful to check if the event is outdated.

        Returns
        -------
        bool
            True if all required objects still exist, False otherwise.
        """
        return np.all(
            [(req_object in req_object.world) for req_object in self.required_objects]
        )

    def _check_event_is_valid(self):
        objects_exist = self.req_objects_exist()
        if self.ignore_blocked:
            objects_available = True
        else:
            objects_available = np.all(
                [not req_object.is_blocked for req_object in self.required_objects]
            )
            if objects_exist and not objects_available:
                warn(
                    "Event "
                    + str(self)
                    + " tried to access a blocked object, but is not allowed to do so. [Check whether `ignore_blocked` needs to be set.]"
                )
        return objects_exist and objects_available

    def _deregister_from_objects(self):
        for req_object in self.required_objects:
            req_object.required_by_events.remove(self)

    @abstractmethod
    def _main_effect(self):
        """Resolve the main effect of the event.

        This is the main method that needs to be overwritten
        by subclasses.

        Returns
        -------
        None or dict
            dict may optionally be used to pass information that
            can be used by a protocol or callbacks. Will be used
            to update the return dict of the resolve method.

        """
        pass

    def resolve(self):
        """Resolve the event.

        Returns
        -------
        dict
            The return dict dict can be used by a protocol or
            callbacks. Specific events may provide additional
            key-value pairs, but will always contain at least:

            "event" : Event
                The event object itself. While all necessary
                information should be provided with separate
                keys, this can be used as a fallback.
            "event_type" : str
                The type property of this event.
            "resolve_successful" : bool
                False if something prevented the resolution
                of the event, e.g. the required quantum
                objects no longer exist. Note that this indicates
                only whether the event could be resolved according
                to the event system rules, and not the
                success or failure of an event with an inherently
                probabilistic effect (such as entanglement purification).
        """
        if self._check_event_is_valid():
            main_return_dict = self._main_effect()
            try:
                self._return_dict.update(main_return_dict)
            except TypeError:
                # expected to happen when self._main_effect() returns None
                pass
        else:
            self._return_dict.update({"resolve_successful": False})
        self._deregister_from_objects()
        # callbacks after resolving
        for callback_func in self._callback_functions:
            callback_func(self._return_dict)
        return self._return_dict

    def add_callback(self, callback_func):
        """Add a callback to this event.

        Multiple callbacks added this way will resolve in the order they were
        added.

        Parameters
        ----------
        callback_func : callable
            This function will be called with the `_return_dict` as an argument
            after the event is resolved.

        Returns
        -------
        None

        """
        self._callback_functions += [callback_func]


class GenericEvent(Event):
    """Event that executes arbitrary function.

    Additional information in return dict of resolve method: whatever `resolve_function` returns.

    Parameters
    ----------
    time : scalar
        Time at which the event will be resolved.
    resolve_function : callable
        Function that will be called when the resolve method is called.
    *args : any
        args for resolve_function.
    required_objects : list of QuantumObjects, or None
        Keyword only argument. Default: None
    priority : int
        Keyword only argument. Default: 20
    ignore_blocked: bool
        Keyword only argument. Default: False
    callback_functions : list of callables, or None
        these will be called in order, after the event has been resolved.
        Callbacks can also be added with the add_callback method.
        Default: None
    **kwargs : any
        kwargs for resolve_function.

    """

    def __init__(
        self,
        time,
        resolve_function,
        *args,
        required_objects=None,
        priority=20,
        ignore_blocked=False,
        callback_functions=None,
        **kwargs,
    ):
        self._resolve_function = resolve_function
        self._resolve_function_args = args
        self._resolve_function_kwargs = kwargs
        super().__init__(
            time=time,
            required_objects=required_objects,
            priority=priority,
            ignore_blocked=ignore_blocked,
            callback_functions=callback_functions,
        )

    def __repr__(self):
        return (
            self.__class__.__name__
            + f"(time={self.time}, resolve_function={self._resolve_function},"
            + ", ".join(map(str, self._resolve_function_args))
            + f"required_objects={self.required_objects}, priority={self.priority}, ignore_blocked={self.ignore_blocked}, "
            + f"callback_functions={self._callback_functions}, "
            + ", ".join(
                [
                    "{}={}".format(str(k), str(v))
                    for k, v in self._resolve_function_kwargs.items()
                ]
            )
            + ")"
        )

    def _main_effect(self):
        return self._resolve_function(
            *self._resolve_function_args, **self._resolve_function_kwargs
        )


class SourceEvent(Event):
    """An Event generating an entangled pair.

    Additional information in return dict of resolve method:

    "source" : Source
        The source that generated the pair.
    "output_pair" : Pair
        The pair that was generated.

    Parameters
    ----------
    time : scalar
        Time at which the event will be resolved.
    source : Source
        The source object generating the entangled pair.
    initial_state : np.ndarray
        Density matrix of the two qubit system being generated.
    callback_functions : list of callables, or None
        these will be called in order, after the event has been resolved.
        Callbacks can also be added with the add_callback method.
        Default: None
    *args, **kwargs :
        additional optional args and kwargs to pass to the the
        generate_pair method of `source`

    Attributes
    ----------
    source
    initial_state
    generation_args : additional args for the generate_pair method of source
    generation_kwargs : additional kwargs for the generate_pair method of source

    """

    def __init__(
        self, time, source, initial_state, callback_functions=None, *args, **kwargs
    ):
        self.source = source
        self.initial_state = initial_state
        self.generation_args = args
        self.generation_kwargs = kwargs
        super().__init__(
            time=time,
            required_objects=[self.source, *self.source.target_stations],
            callback_functions=callback_functions,
        )

    def __repr__(self):
        return (
            self.__class__.__name__
            + f"(time={self.time}, source={self.source}, initial_state={self.initial_state}, "
            + f"callback_functions={self._callback_functions}, "
            + ", ".join(map(str, self.generation_args))
            + ", ".join(
                [
                    "{}={}".format(str(k), str(v))
                    for k, v in self.generation_kwargs.items()
                ]
            )
            + ")"
        )

    def __str__(self):
        return (
            f"{self.__class__.__name__} at time={self.time} generating a state between stations "
            + ", ".join([x.label for x in self.source.target_stations])
            + "."
        )

    def _main_effect(self):
        """Resolve the event.

        Generates a pair at the target stations of `self.source`.

        Returns
        -------
        dict
            The return_dict of this event is updated with this.

        """
        new_pair = self.source.generate_pair(
            self.initial_state, *self.generation_args, **self.generation_kwargs
        )
        return {"source": self.source, "output_pair": new_pair}


class MultiSourceEvent(Event):
    """An Event generating an entangled maultipartite state.

    Additional information in return dict of resolve method:

    "source" : SourceMult
        The source that generated the multipartite entangled state.
    "output_pair" : MultiQubit
        The entagled state that was generated.

    Parameters
    ----------
    time : scalar
        Time at which the event will be resolved.
    source : SourceMulti
        The source object generating the entangled n-qubit state.
    initial_state : np.ndarray
        Density matrix of the n-qubit system being generated.
    callback_functions : list of callables, or None
        these will be called in order, after the event has been resolved.
        Callbacks can also be added with the add_callback method.
        Default: None
    *args, **kwargs :
        additional optional args and kwargs to pass to the the
        generate_pair method of `source`

    Attributes
    ----------
    source
    initial_state
    generation_args : additional args for the generate_pair method of source
    generation_kwargs : additional kwargs for the generate_pair method of source

    """

    def __init__(
        self, time, source, initial_state, callback_functions=None, *args, **kwargs
    ):
        self.source = source
        self.initial_state = initial_state
        self.generation_args = args
        self.generation_kwargs = kwargs
        super().__init__(
            time=time,
            required_objects=[self.source, *self.source.target_stations],
            callback_functions=callback_functions,
        )

    def __repr__(self):
        return (
            self.__class__.__name__
            + f"(time={self.time}, source={self.source}, initial_state={self.initial_state}, "
            + f"callback_functions={self._callback_functions}, "
            + ", ".join(map(str, self.generation_args))
            + ", ".join(
                [
                    "{}={}".format(str(k), str(v))
                    for k, v in self.generation_kwargs.items()
                ]
            )
            + ")"
        )

    def __str__(self):
        return (
            f"{self.__class__.__name__} at time={self.time} generating a state between stations "
            + ", ".join([x.label for x in self.source.target_stations])
            + "."
        )

    def _main_effect(self):
        """Resolve the event.

        Generates an entangled n-qubit state at the target stations of `self.source`.

        Returns
        -------
        dict
            The return_dict of this event is updated with this.

        """
        new_multi_qubit = self.source.generate_multi_qubit(
            self.initial_state, *self.generation_args, **self.generation_kwargs
        )
        return {"source": self.source, "output_state": new_multi_qubit}


class EntanglementSwappingEvent(Event):
    """An event to perform entanglement swapping.

    Additional information in return dict of resolve method:

    "output_pair" : Pair
        The resulting pair after the entanglement swapping operation.
    "swapping_station" : Station
        The station that performed the entanglement swapping.

    Parameters
    ----------
    time : scalar
        Time at which the event will be resolved.
    pairs : list of Pairs
        The left pair and the right pair.
    station : Station
        The station where the entanglement swapping is performed.
    callback_functions : list of callables, or None
        these will be called in order, after the event has been resolved.
        Callbacks can also be added with the add_callback method.
        Default: None

    Attributes
    ----------
    pairs
    station

    """

    def __init__(self, time, pairs, station, callback_functions=None):
        self.pairs = pairs
        self.station = station
        super().__init__(
            time=time,
            required_objects=self.pairs
            + [qubit for pair in self.pairs for qubit in pair.qubits],
            callback_functions=callback_functions,
        )

    def __repr__(self):
        return (
            self.__class__.__name__
            + f"(time={self.time}, pairs={self.pairs}), "
            + f"station={self.station}, "
            + f"callback_functions={self._callback_functions}"
        )

    def __str__(self):
        return (
            f"{self.__class__.__name__} at time={self.time} using pairs "
            + ", ".join([x.label for x in self.pairs])
            + "."
        )

    def _main_effect(self):
        """Resolve the event.

        Performs entanglement swapping between the two pairs and generates the
        appropriate Pair object for the long-distance pair.

        Returns
        -------
        dict
            The return_dict of this event is updated with this.

        """
        pair1, pair2 = self.pairs
        # find qubits at swapping station
        swapping_qubits = []
        swapping_indices = []
        leftover_qubits = []
        leftover_indices = []
        for idx, qubit in enumerate(pair1.qubits):
            if qubit in self.station.qubits:
                swapping_qubits += [qubit]
                swapping_indices += [idx]
            else:
                leftover_qubits += [qubit]
                leftover_indices += [idx]
        assert len(swapping_qubits) == 1
        for idx, qubit in enumerate(pair2.qubits):
            if qubit in self.station.qubits:
                swapping_qubits += [qubit]
                swapping_indices += [idx + 2]
            else:
                leftover_qubits += [qubit]
                leftover_indices += [idx + 2]
        assert len(swapping_qubits) == 2
        pair1.update_time()
        pair2.update_time()
        four_qubit_state = mat.tensor(pair1.state, pair2.state)
        four_qubit_state = mat.reorder(
            rho=four_qubit_state,
            sys=[
                leftover_indices[0],
                swapping_indices[0],
                swapping_indices[1],
                leftover_indices[1],
            ],
        )
        noise_model = self.station.BSM_noise_model
        # non-ideal-bell-measurement
        if noise_model.channel_before is not None:
            noise_channel = noise_model.channel_before
            if noise_channel.n_qubits == 4:
                four_qubit_state = noise_channel(four_qubit_state)
            elif noise_channel.n_qubits == 2:
                four_qubit_state = noise_channel.apply_to(
                    rho=four_qubit_state, qubit_indices=[1, 2]
                )
            else:
                raise ValueError(
                    "Error Channel: "
                    + str(noise_channel)
                    + " is not supported by Bell State Measurement. Expects a 2- or 4-qubit channel."
                )
        if noise_model.map_replace is not None:
            two_qubit_state = noise_model.map_replace(four_qubit_state)
        else:  # do the main thing
            my_proj = mat.tensor(mat.I(2), mat.phiplus, mat.I(2))
            two_qubit_state = np.dot(np.dot(mat.H(my_proj), four_qubit_state), my_proj)
            two_qubit_state = two_qubit_state / np.trace(two_qubit_state)
        if noise_model.channel_after is not None:
            # not sure this even makes sense in this context because qubits at station are expected to be gone
            noise_channel = noise_model.channel_after
            assert noise_channel.n_qubits == 2
            two_qubit_state = noise_channel(two_qubit_state)
        new_pair = quantum_objects.Pair(
            world=pair1.world,
            qubits=leftover_qubits,
            initial_state=two_qubit_state,
        )
        # cleanup
        for qubit in swapping_qubits:
            qubit.destroy()
        pair1.destroy()
        pair2.destroy()
        return {"output_pair": new_pair, "swapping_station": self.station}


class DiscardQubitEvent(Event):
    """Event to discard a qubit and associated pair.

    For example if the qubit sat in memory too long and is discarded.

    Additional information in return dict of resolve method: None

    Parameters
    ----------
    time : scalar
        Time at which the event will be resolved.
    qubit : Qubit
        The Qubit that will be discarded.
    priority : int
        Default: 39 (because discard events should get processed last)
    ignore_blocked : bool
        Whether the event should act on blocked quantum objects. Default: True
    callback_functions : list of callables, or None
        these will be called in order, after the event has been resolved.
        Callbacks can also be added with the add_callback method.
        Default: None

    Attributes
    ----------
    qubit

    """

    def __init__(
        self, time, qubit, priority=39, ignore_blocked=True, callback_functions=None
    ):
        self.qubit = qubit
        super().__init__(
            time=time,
            required_objects=[self.qubit],
            priority=priority,
            ignore_blocked=ignore_blocked,
            callback_functions=callback_functions,
        )

    def __repr__(self):
        return (
            self.__class__.__name__
            + f"(time={self.time}, qubit={self.qubit}, priority={self.priority}, ignore_blocked={self.ignore_blocked}), "
            + f"callback_functions={self._callback_functions}"
        )

    def __str__(self):
        return f"{self.__class__.__name__} at time={self.time} to discard {self.qubit.label}."

    def _main_effect(self):
        """Discards the qubit and associated pair, if the qubit still exists.

        Returns
        -------
        dict
            The return_dict of this event is updated with this.

        """
        qubit_pair = self.qubit.higher_order_object
        if qubit_pair is not None:
            for qubit in qubit_pair.qubits:
                qubit.destroy()
            qubit_pair.destroy()
        else:
            self.qubit.destroy()
        return {}


class EntanglementPurificationEvent(Event):
    """Perform a step of an entanglement purification protocol.

    Additional information in return dict of resolve method:

    "output_pair" : Pair
        The output pair of the entanglement purification step.
    "is_successful" : bool
        True if the entanglement purification was successful,
        false if not.

    Parameters
    ----------
    time : scalar
        Time at which the event will be resolved.
    pairs : list of Pairs
        The pairs involved in the entanglement purification protocol. Make
        sure these are at the correct stations and have the same qubit ordering.
    communication_time : scalar
        how long it takes for the result of the protocol to be communcated
        the remaining pair will be blocked for that amount of time
    protocol : {"dejmps"} or callable
        Can be one of the pre-defined or an arbitrary callable that takes
        a tensor product of pair states as input and returns a tuple of
        (success probability, state of a single pair) back.
        So far only supports n->1 protocols.
    callback_functions : list of callables, or None
        these will be called in order, after the event has been resolved.
        Callbacks can also be added with the add_callback method.
        Default: None

    Attributes
    ----------
    pairs
    protocol
    communication_time

    """

    def __init__(
        self,
        time,
        pairs,
        communication_time,
        protocol="dejmps",
        callback_functions=None,
    ):
        self.pairs = pairs
        if protocol == "dejmps":
            self.protocol = dejmps_protocol
        elif callable(protocol):
            self.protocol = protocol
        else:
            raise ValueError(
                "EntanglementPurificationEvent got a protocol type that is not supported: "
                + repr(protocol)
            )
        self.communication_time = communication_time
        super().__init__(
            time=time,
            required_objects=self.pairs
            + [qubit for pair in self.pairs for qubit in pair.qubits],
            callback_functions=callback_functions,
        )

    def __repr__(self):
        return (
            self.__class__.__name__
            + f"(time={self.time}, pairs={self.pairs}, protocol={self.protocol}, "
            + f"communication_time={self.communication_time}), "
            + f"callback_functions={self._callback_functions}"
        )

    def __str__(self):
        return (
            f"{self.__class__.__name__} at time={self.time} using pairs "
            + ", ".join([x.label for x in self.pairs])
            + f" with protocol {self.protocol}."
        )

    def _main_effect(self):
        """Probabilistically performs the entanglement purification protocol.

        Returns
        -------
        dict
            The return_dict of this event is updated with this.

        """
        # probably could use a check that pairs are between same stations?
        for pair in self.pairs:
            pair.update_time()
        rho = mat.tensor(*[pair.state for pair in self.pairs])
        p_suc, state = self.protocol(rho)
        output_pair = self.pairs[0]
        output_pair.state = state
        output_pair.is_blocked = True
        output_pair.qubit1.is_blocked = True
        output_pair.qubit2.is_blocked = True
        for pair in self.pairs[1:]:  # pairs that have been destroyed in the process
            pair.qubits[0].destroy()
            pair.qubits[1].destroy()
            pair.destroy()
        if np.random.random() <= p_suc:  # if successful
            unblock_event = UnblockEvent(
                time=self.time + self.communication_time,
                quantum_objects=[output_pair, output_pair.qubit1, output_pair.qubit2],
            )
            self.event_queue.add_event(unblock_event)
            return {"output_pair": output_pair, "is_successful": True}
        else:  # if unsuccessful

            def destroy_function():
                output_pair.destroy()
                output_pair.qubits[0].destroy()
                output_pair.qubits[1].destroy()
                return {
                    "destroyed_objects": [
                        output_pair,
                        output_pair.qubits[0],
                        output_pair.qubits[1],
                    ]
                }

            destroy_event = GenericEvent(
                time=self.time + self.communication_time,
                resolve_function=destroy_function,
                required_objects=[output_pair],
                priority=0,
                ignore_blocked=True,
            )
            self.event_queue.add_event(destroy_event)
            return {"output_pair": output_pair, "is_successful": False}


class UnblockEvent(Event):
    """Unblock a set of quantum objects.

    This is useful to mark the time when necessary classical information has
    arrived and the quantum objects may be used by the protocol again.
    (e.g. after entanglement purification)

    Additional information in return dict of resolve method:

    "unblocked_objects" : list of WorldObject
        All objects that were unblocked by this event.


    Parameters
    ----------
    time : scalar
        Time at which the event will be resolved.
    quantum_objects : list of QuantumObjects
        The quantum objects to be unblocked.
    priority : int (expected 0...39)
        Default: 0 (because unblocking should happen as soon as possible)
    callback_functions : list of callables, or None
        these will be called in order, after the event has been resolved.
        Callbacks can also be added with the add_callback method.
        Default: None

    Attributes
    ----------
    quantum_objects

    """

    def __init__(self, time, quantum_objects, priority=0, callback_functions=None):
        self.quantum_objects = quantum_objects
        super().__init__(
            time=time,
            required_objects=self.quantum_objects,
            priority=priority,
            ignore_blocked=True,
            callback_functions=callback_functions,
        )

    def __repr__(self):
        return (
            self.__class__.__name__
            + f"(time={self.time}, quantum_objects={self.quantum_objects}, priority={self.priority}), "
            + f"callback_functions={self._callback_functions}"
        )

    def __str__(self):
        return (
            f"{self.__class__.__name__} at time={self.time} for objects "
            + ", ".join([x.label for x in self.quantum_objects])
            + "."
        )

    def _main_effect(self):
        for quantum_object in self.quantum_objects:
            quantum_object.is_blocked = False
        return {"unblocked_objects": self.quantum_objects}


class MeasurementEvent(Event):
    """An Event that measures the quantum state at a station

    Additional information in return dict of resolve method:

    Parameters
    ----------

    time: scalar
        Time at which the event will be resolved.
    qubits:List of Qubits
        The qubits which are being measured
    station: Stations
        the stations where the measurement is performed.
    eigenstates: list of states
        list of the states which are part of the 1 / -1 eigenspace. These will be used for the projectors
        Default: computational basis
    callback_functions: list of callables, or None
        these will be called in order, after the event has been resolved.
        Callbacks can also be added with the add_callback method.
        Default: None

    Attributes
    ----------

    Current Assumptions
    -------------------

    """

    def __init__(
        self, time, qubits, stations, rng=None, base=None, callback_functions=None
    ):
        self.qubits = qubits
        self.stations = stations
        super().__init__(
            time,
            required_objects=[qubit for qubit in self.qubits],
            callback_functions=callback_functions,
        )

        if base is None:
            eigenspace_0 = [mat.z0]
            eigenspace_1 = [mat.z1]
            for i in range(len(qubits) - 1):
                eigenspace_0_new = [mat.tensor(ket, mat.z0) for ket in eigenspace_0] + [
                    mat.tensor(ket, mat.z1) for ket in eigenspace_1
                ]
                eigenspace_1_new = [mat.tensor(ket, mat.z1) for ket in eigenspace_0] + [
                    mat.tensor(ket, mat.z0) for ket in eigenspace_1
                ]
                eigenspace_0 = eigenspace_0_new
                eigenspace_1 = eigenspace_1_new
            self.base = [eigenspace_0, eigenspace_1]

        else:
            self.base = base
        if rng is None:
            self.rng = np.random.default_rng()
        else:
            self.rng = rng

    def __repr__(self):
        return (
            self.__class__.__name__
            + f"(time={self.time},station={self.station}, eigenspaces = {self.base[0],self.base[1]},"
            + f"callback_functions={self._callback_functions}"
            + ")"
        )

    def __str__(self):
        return (
            f"{self.__class__.__name__} at time={self.time} measuring state , {self.station.label} at station {self.station.label}"
            + "."
        )

    def _main_effect(self):
        """Resolve the event

        Measurement of a qubit at the station 'self.station'

        Returns
        -------
        dict
            The return_dict of this event is updated with this.
        """

        # for now we assume that all qubits are from the same higher order object. If multiple, the two individual multiqubits systems should be combined to one big one.
        multiqubit = self.qubits[0].higher_order_object

        # should not happen typically
        # one could measure a single qubit, but without higher order object, there is no way to get to the density state. Also, in terms of requsim, it should be uninteresting
        # could be pair is higher order instance, but that shouldnt happen in our case. Furthermore, the idea is to generalize pair into MultiQubit so the scenario where the qubit is part of a pair is technically covered.
        assert multiqubit is not None

        # make sure multiqubit is updated
        multiqubit.update_time()

        measuring_qubit = []
        measuring_index = []
        rest_qubits = []
        rest_index = []

        # what if the qubits are from two different systems?

        for idx, qubit in enumerate(multiqubit._qubits):
            if qubit in self.qubits:
                measuring_qubit += [qubit]
                measuring_index += [idx]
            else:
                rest_qubits += [qubit]
                rest_index += [idx]

        assert len(measuring_qubit) >= 1

        rho = multiqubit.state
        rho_reordered = mat.reorder(
            rho=rho, sys=[measuring_index[0]] + [ind for ind in rest_index]
        )

        # possiblity for sanity check
        # also len(measuring_index) + len(rest_index) should also be N
        N = int(np.log2(rho.shape[0]))

        # compute projectors (maybe write this outside of this class)
        proj = []
        if N > len(measuring_qubit):
            proj_1 = [
                mat.tensor(
                    eigstate @ mat.H(eigstate), mat.I(2 ** (N - len(measuring_qubit)))
                )
                for eigstate in self.base[0]
            ]
            proj.append(np.sum(proj_1, axis=0))
            proj_2 = [
                mat.tensor(
                    eigstate @ mat.H(eigstate), mat.I(2 ** (N - len(measuring_qubit)))
                )
                for eigstate in self.base[1]
            ]
            proj.append(np.sum(proj_2, axis=0))
        else:
            proj_1 = [
                mat.tensor(eigstate @ mat.H(eigstate)) for eigstate in self.base[0]
            ]
            proj.append(np.sum(proj_1, axis=0))
            proj_2 = [
                mat.tensor(eigstate @ mat.H(eigstate)) for eigstate in self.base[1]
            ]
            proj.append(np.sum(proj_2, axis=0))

        # calculate probabilities
        probs = []

        p0 = np.trace(proj[0] @ rho_reordered)
        p1 = np.trace(proj[1] @ rho_reordered)

        # rounding of simulation errors
        if np.isclose(np.real(p0), 0):
            p0 = 0 + np.imag(p0) * 1j
        if np.isclose(np.real(p1), 0):
            p1 = 0 + np.imag(p1) * 1j
        p0 = np.real_if_close(p0)
        p1 = np.real_if_close(p1)

        # sanity checks
        assert np.imag(p0) == 0, p0
        assert np.imag(p1) == 0, p1
        assert np.real(p0) >= 0, p0
        assert np.real(p1) >= 0, p1

        probs.append(np.real(p0))
        probs.append(np.real(p1))

        # random choice of outcome
        choice = self.rng.choice(2, 1, p=probs)[0]

        if N > len(measuring_qubit):
            rho_new = proj[choice] @ rho_reordered @ proj[choice] / probs[choice]
            rho_new = mat.ptrace(rho_new, [0])
        else:
            rho_new = np.empty(0)

        # make the rho_new the new Multiqubit state involving all stations except thesself.station
        assert len(rest_qubits) == N - len(measuring_qubit)
        assert (rho_new.shape[0] == 0 and N - len(measuring_qubit) == 0) or int(
            np.log2(rho_new.shape[0])
        ) == N - len(measuring_qubit)
        if N > len(measuring_qubit):
            new_multi = quantum_objects.MultiQubit(
                world=self.stations[0].world, qubits=rest_qubits, initial_state=rho_new
            )

        # cleanup
        for qubit in measuring_qubit:
            qubit.destroy()
        multiqubit.destroy()
        return {
            "measurement_outcome": choice,
            "measurement_station": self.stations,
        }


# -----------------TCP protocol functions -----------------#
from functools import lru_cache


@lru_cache(maxsize=None)  # this will be getting called a lot with the same input
def _mask_a(j, graph):
    m = ["0"] * graph.N
    short_string = format(j, "0" + str(len(graph.a)) + "b")
    for bit, idx in zip(short_string, graph.a):
        m[idx] = bit
    long_string = "".join(m)
    return int(long_string, base=2)


@lru_cache(maxsize=None)  # this will be getting called a lot with the same input
def _mask_b(j, graph):
    m = ["0"] * graph.N
    short_string = format(j, "0" + str(len(graph.b)) + "b")
    for bit, idx in zip(short_string, graph.b):
        m[idx] = bit
    long_string = "".join(m)
    return int(long_string, base=2)


def p1_var(rho, sigma, graph):
    mu = np.zeros(len(rho))
    for i in range(2**graph.N):
        j = i & (_mask_b((1 << len(graph.b)) - 1, graph))
        for k in range(2 ** len(graph.b)):
            m = _mask_b(k, graph)
            mu[i] += rho[(i ^ j) ^ m] * sigma[i ^ m]
    if np.any(mu < 0):
        mu = np.copy(mu)
        mu[mu < 0] = 0
    prob = np.sum(mu)
    return prob, mu / prob


def p2_var(rho, sigma, graph):
    mu = np.zeros(len(rho))
    for i in range(2**graph.N):
        j = i & (_mask_a((1 << len(graph.a)) - 1, graph))
        for k in range(2 ** len(graph.a)):
            m = _mask_a(k, graph)
            mu[i] += rho[(i ^ j) ^ m] * sigma[i ^ m]
    if np.any(mu < 0):
        mu = np.copy(mu)
        mu[mu < 0] = 0
    prob = np.sum(mu)
    return prob, mu / prob


class TCP_Purifying_Event_graph(Event):

    def __init__(
        self,
        time,
        multiqubits,
        graph,
        communication_time,
        callback_functions=None,
        option="P1",
    ):
        assert option == "P1" or option == "P2"
        self.option = option
        self.multiqubits = multiqubits
        self.graph = graph
        self.communication_time = communication_time
        super().__init__(
            time=time,
            required_objects=self.multiqubits
            + [qubit for multiqubit in self.multiqubits for qubit in multiqubit.qubits],
            callback_functions=callback_functions,
        )

    def __repr__(self):
        return (
            self.__class__.__name__
            + f"(time={self.time}, multiqubits={self.multiqubits}), "
            + f"communication_time={self.communication_time}, "
            + f"ccallback_functions={self._callback_functions}"
        )

    def __str__(self):
        return (
            f"{self.__class__.__name__} at time={self.time} using multiqubits "
            + ", ".join([x.label for x in self.multiqubits])
            + "."
        )

    def _main_effect(self):
        """
        Resolve the event.

        Perform the TCP algorithm via the graph epp package.

        Returns
        -------
        dict
            the return_dict of this event is updated with this.
        """
        for multiqubit in self.multiqubits:
            multiqubit.update_time()
        assert len(self.multiqubits) == 2  # should be two copies we purify
        rho = self.multiqubits[0].state
        sigma = self.multiqubits[1].state
        rho = self.graph.t_matrix @ rho @ mat.H(self.graph.t_matrix)
        sigma = self.graph.t_matrix @ sigma @ mat.H(self.graph.t_matrix)
        if self.option == "P1":
            p_suc, output_state = p1_var(np.diag(rho), np.diag(sigma), self.graph)
        else:
            p_suc, output_state = p2_var(np.diag(rho), np.diag(sigma), self.graph)
        output = self.multiqubits[0]
        output.state = (
            mat.H(self.graph.t_matrix) @ np.diag(output_state) @ self.graph.t_matrix
        )
        output.is_blocked = True
        for qbit in output.qubits:
            qbit.is_blocked = True
        for multiqubit in self.multiqubits[1:]:
            for qb in multiqubit.qubits:
                qb.destroy()
            multiqubit.destroy()

        if np.random.random() <= p_suc:  # success
            unblock_event = UnblockEvent(
                time=self.time + self.communication_time,
                quantum_objects=[output] + [qbit for qbit in output.qubits],
            )
            self.event_queue.add_event(unblock_event)
            return {"output_multiqubit": output, "is_successful": True}

        else:  # fail

            def destroy_function():
                output.destroy()
                for qubit in output.qubits:
                    qubit.destroy()
                return {
                    "destroyed_objects": [output] + [qubit for qubit in output.qubits]
                }

            destroy_event = GenericEvent(
                time=self.time + self.communication_time,
                resolve_function=destroy_function,
                required_objects=[output],
                priority=0,
                ignore_blocked=True,
            )
            self.event_queue.add_event(destroy_event)
            return {"output_multiqubit": output, "is_successful": False}


# -------LEP protocol functions----------#


@lru_cache(maxsize=None)
def _mask_k(j, graph, subset):
    """Spread a bit string on a subset to the whole bitstring.

    Takes an int representing a bit string of length len(myset)
    and spreads it to a length graph.N bit string with the bits set at the
    correct places.

    Example: graph.N = 4, myset = (0, 2), j=3 (bitstring "11")
             will return 10 (bitstring "1010")

    Example: graph.N = 4, myset = (0, 2), j=1 (bitstring "01")
             will return 2 (bitstring "0010")

    Parameters
    ----------
    j : int
        Representing a bit string of length len(subset).
    graph : Graph
        The graph, basically just here for graph.N
    subset : tuple of ints
        A subset of vertices of the graph. Ideally use a tuple not a list to
        allow caching to work.

    Returns
    -------
    int
        Representing a bit string of length graph.N, i.e. `j` spread out over
        the appropriate positions in the bit string.

    """
    m = ["0"] * graph.N
    short_string = format(j, "0" + str(len(subset)) + "b")
    for bit, idx in zip(short_string, subset):
        m[idx] = bit
    long_string = "".join(m)
    return int(long_string, base=2)


def pk(rho, sigma, graph1, graph2, subset):
    """Perform sub-protocol P_k.

    A sub-protocol of the entanglement purification protocol for all graph
    states. Implements equation (8) of Phys. Rev. A 74, 052316 (2006)
    Preprint: https://arxiv.org/abs/quant-ph/0606090

    See docstring of p1 for comment on the iterations and bit strings.

    Parameters
    ----------
    rho : np.ndarray
        Diagonal entries of a density matrix in the graph state basis
        corresponding to `graph1`. Main input state.
    sigma : np.ndarray
        Diagonal entries of a density matrix in the graph state basis
        corresponding to `graph2`. Auxiliary input state. Make sure it
        has the same number of qubits as `rho` (expand with unconnected
        vertices if needed).
    graph1 : Graph
        The main graph of the protocol.
    graph2 : Graph
        The auxiliary graph for the k-th subset for the k-th sub-protocol P_k.
        Make sure it has the same number of vertices as `graph1`
        (expand with unconnected vertices if needed).
    subset : tuple of ints
        A subset of vertices, corresponding to the k-th subset.

    Returns
    -------
    np.ndarray
        The output state of the protocol, assuming the purification step was
        successful.

    """
    mu = np.zeros(len(rho))
    other_set = tuple(i for i in range(graph1.N) if i not in subset)
    for i in range(2**graph1.N):
        j = i & (_mask_k((1 << len(other_set)) - 1, graph1, other_set))
        for k in range(2 ** len(other_set)):
            m = _mask_k(k, graph1, other_set)
            mu[i] += rho[(i ^ j) ^ m] * sigma[i ^ m]
    prob = np.sum(mu)
    return prob, mu / prob


class LEP_Purifying_Event_graph(Event):

    def __init__(
        self,
        time,
        multiqubits,
        graphs,
        communication_time,
        error_loc,
        callback_functions=None,
    ):
        self.multiqubits = multiqubits
        self.graph_1 = graphs[0]
        self.graph_2 = graphs[1]
        self.communication_time = communication_time
        self.error_loc = error_loc
        super().__init__(
            time=time,
            required_objects=self.multiqubits
            + [qubit for multiqubit in self.multiqubits for qubit in multiqubit.qubits],
            callback_functions=callback_functions,
        )

    def __repr__(self):
        return (
            self.__class__.__name__
            + f"(time={self.time}, multiqubits={self.multiqubits}), "
            + f"communication_time={self.communication_time}, "
            + f"ccallback_functions={self._callback_functions}"
        )

    def __str__(self):
        return (
            f"{self.__class__.__name__} at time={self.time} using multiqubits "
            + ", ".join([x.label for x in self.multiqubits])
            + "."
        )

    def _main_effect(self):
        """
        Resolve the event.

        Perform the LEP algorithm via the graph epp package.

        Returns
        -------
        dict
            the return_dict of this event is updated with this.
        """
        for multiqubit in self.multiqubits:
            multiqubit.update_time()
        assert len(self.multiqubits) == 2  # should be two copies we purify
        rho = self.multiqubits[0].state
        sigma = self.multiqubits[1].state
        rho = (
            self.graph_1.t_matrix @ rho @ mat.H(self.graph_1.t_matrix)
        )  # to graph state basis
        sigma = self.graph_2.t_matrix @ sigma @ mat.H(self.graph_2.t_matrix)
        p_suc, output_state = pk(
            np.diag(rho), np.diag(sigma), self.graph_1, self.graph_2, self.error_loc
        )
        output = self.multiqubits[0]
        output.state = (
            mat.H(self.graph_1.t_matrix) @ np.diag(output_state) @ self.graph_1.t_matrix
        )
        output.is_blocked = True
        for qbit in output.qubits:
            qbit.is_blocked = True
        for multiqubit in self.multiqubits[1:]:
            for qb in multiqubit.qubits:
                qb.destroy()
            multiqubit.destroy()

        if np.random.random() <= p_suc:  # success
            unblock_event = UnblockEvent(
                time=self.time + self.communication_time,
                quantum_objects=[output] + [qbit for qbit in output.qubits],
            )
            self.event_queue.add_event(unblock_event)
            return {"output_multiqubit": output, "is_successful": True}

        else:  # fail

            def destroy_function():
                output.destroy()
                for qubit in output.qubits:
                    qubit.destroy()
                return {
                    "destroyed_objects": [output] + [qubit for qubit in output.qubits]
                }

            destroy_event = GenericEvent(
                time=self.time + self.communication_time,
                resolve_function=destroy_function,
                required_objects=[output],
                priority=0,
                ignore_blocked=True,
            )
            self.event_queue.add_event(destroy_event)
            return {"output_multiqubit": output, "is_successful": False}


# from here is Jankas part, combining bells to ghz


def _generate_merge_proj_func(num_qubits):
    z0s = [mat.z0] * num_qubits
    z0s = mat.tensor(*z0s)
    z0s_minus_1 = [mat.z0] * (num_qubits - 1)
    z0s_minus_1 = mat.tensor(*z0s_minus_1)
    z1s = [mat.z1] * num_qubits
    z1s = mat.tensor(*z1s)
    proj = z0s @ mat.H(z0s) + mat.tensor(mat.z1, z0s_minus_1) @ mat.H(z1s)

    def proj_func(rho):
        return proj @ rho @ mat.H(proj)

    return proj_func


def _project_on_x0(rho):
    proj = mat.x0 @ mat.H(mat.x0)
    return proj @ rho @ mat.H(proj)


class ConnectBellsToGHZEvent(Event):
    """Connect multiple Bell pairs meeting at a station to a GHZ state.

    Note: if only two Bell pairs are specified this is equivalent to entanglement swapping.

    Additional information in return dict of resolve method:

    "output_state" : MultiQubit
        The final GHZ state generated by the connection operation.
    "connecting_station" : Station
        The station where the connection operation was performed.

    Parameters
    ----------
    time : scalar
        Time at which the event will be resolved.
    pairs : list[Pair or MultiQubit]
        The left pair and the right pair.
    station : Station
        The station where the entanglement swapping is performed.
    callback_functions : list of callables, or None
        these will be called in order, after the event has been resolved.
        Callbacks can also be added with the add_callback method.
        Default: None

    """

    def __init__(self, time, pairs, station, callback_functions=None):
        self.pairs = pairs
        self.station = station
        super().__init__(
            time=time,
            required_objects=pairs + [qubit for pair in pairs for qubit in pair.qubits],
            callback_functions=callback_functions,
        )

    def __repr__(self):
        return (
            self.__class__.__name__
            + f"(time={self.time}, pairs={self.pairs}), "
            + f"station={self.station}, "
            + f"callback_functions={self._callback_functions}"
        )

    def __str__(self):
        return (
            f"{self.__class__.__name__} at time={self.time} using pairs "
            + ", ".join([x.label for x in self.pairs])
            + "."
        )

    def _main_effect(self):
        """Resolve the event.

        Performs a measurement to connect Bell pairs to a GHZ state.

        Returns
        -------
        dict
            The return_dict of this event is updated with this.
        """
        # some stuff here is written so in theory it should also work with MultiQubit and not only Pair objects
        all_qubits = [qubit for pair in self.pairs for qubit in pair.qubits]
        # assert every pair has exactly one qubit at the station
        for pair in self.pairs:
            assert [(qubit in self.station.qubits) for qubit in pair.qubits].count(
                True
            ) == 1
        for pair in self.pairs:
            pair.update_time()
        first_pair = self.pairs[0]
        for idx, qubit in enumerate(first_pair.qubits):
            if qubit in self.station.qubits:
                first_qubit = qubit
                first_index = idx
                break
        state = first_pair.state
        combining_qubits = []
        leftover_qubits = list(first_pair.qubits)
        # maybe this whole thing could be transformed into some tensor transformation
        proj_func = _generate_merge_proj_func(num_qubits=2)
        # combine states one by one to avoid building a very large density matrix
        for current_input in self.pairs[1:]:
            current_length = len(leftover_qubits)
            for idx, qubit in enumerate(current_input.qubits):
                if qubit in self.station.qubits:
                    additional_index = idx
                    combining_qubits += [qubit]
                else:
                    leftover_qubits += [qubit]
            second_index = current_length + additional_index
            state = mat.tensor(state, current_input.state)
            state = apply_m_qubit_map(
                map_func=proj_func,
                qubit_indices=[first_index, second_index],
                rho=state,
            )
            state = mat.ptrace(rho=state, sys=[second_index])
        # then also measure the remaining qubit for the first pair
        state = apply_m_qubit_map(
            map_func=_project_on_x0, qubit_indices=[first_index], rho=state
        )
        state = mat.ptrace(rho=state, sys=[first_index])
        leftover_qubits.remove(first_qubit)
        combining_qubits.append(first_qubit)
        state = state / np.trace(state)
        output = quantum_objects.MultiQubit(
            world=self.pairs[0].world,
            qubits=leftover_qubits,
            initial_state=state,
        )
        # cleanup
        for qubit in combining_qubits:
            qubit.destroy()
        for pair in self.pairs:
            pair.destroy()
        return {"output_state": output, "connecting_station": self.station}


class GeneralMeasurementEvent(Event):
    """An Event that simulates measurements of qubit, but without specific knowledge of the outcome.
    This is a generalization of the above event. The resulting density matrix is changed in a classical ensemble fashion.

    Parameters
    ----------

    time: scalar
        Time at which the event will be resolved.
    qubits:List of Qubits
        The qubits which is being measured.
    station: Stations
        the stations where the measurements are performed.
    base: list
        list of the basis states of the measurement basis which is executed for each station
        Default: computational basis
    callback_functions: list of callables, or None
        these will be called in order, after the event has been resolved.
        Callbacks can also be added with the add_callback method.
        Default: None

    Attributes
    ----------

    Current Assumptions
    -------------------

    """


class EventQueue:
    """Provides methods to queue and resolve Events in order.

    Attributes
    ----------
    queue : list of Events
        An ordered list of future events to resolve.
    current_time : scalar
        The current time of the event queue.

    """

    def __init__(self):
        self.queue = []
        self.current_time = 0
        self._stats = defaultdict(
            lambda: {
                "scheduled": 0,
                "resolved": 0,
                "resolved_successfully": 0,
                "removed": 0,
            }
        )
        self._recurring_filters = []
        self._event_type_callbacks = defaultdict(list)

    def __str__(self):
        return "EventQueue: " + str(self.queue)

    def __len__(self):
        return len(self.queue)

    @property
    def next_event(self):
        """Helper property to access next scheduled event.

        Returns
        -------
        Event or None
            The next scheduled event. None if the event queue is empty.

        """
        try:
            return self.queue[0]
        except IndexError:
            return None

    def _insert_event(self, event):
        """Insert event at appropriate position in the queue.

        This uses bisection instead of sort to avoid needlessly constructing
        (x.time, x.priority) for all events in the queue as would be done by
        list.sort()
        Insertion is done to the right of matching events.

        Parameters
        ----------
        event : Event
            The event that will be inserted.

        Returns
        -------
        None

        """
        lo = 0
        hi = len(self.queue)
        x = (event.time, event.priority)
        while lo < hi:
            mid = (lo + hi) // 2
            mid_event = self.queue[mid]
            if x < (mid_event.time, mid_event.priority):
                hi = mid
            else:
                lo = mid + 1
        self.queue.insert(lo, event)

    def add_event(self, event):
        """Add an event to the queue.

        The queue is sorted again in order to schedule the event at the correct
        time.

        Parameters
        ----------
        event : Event
            The Event to be added to the queue.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If `event.time` is in the past.

        """
        if event.time < self.current_time:
            raise ValueError(
                "EventQueue.add_event tried to schedule an event in the past."
            )
        event.event_queue = self
        self._insert_event(event)
        self._stats[event.type]["scheduled"] += 1
        for event_class, callbacks in self._event_type_callbacks.items():
            if isinstance(event, event_class):
                for callback_func in callbacks:
                    event.add_callback(callback_func)

    def resolve_next_event(self):
        """Remove the next scheduled event from the queue and resolve it.

        Returns
        -------
        dict:
            A dict with at least keys "event_type" and "resolve_successful",
            may have additional keys with additional information that can be
            passed to the protocol.

        """
        for recurring_filter in self._recurring_filters:
            recurring_filter["counter"] += 1
            if recurring_filter["counter"] > recurring_filter["filter_interval"]:
                self.remove_by_condition(condition=recurring_filter["condition"])
                recurring_filter["counter"] = 0

        event = self.queue[0]
        self.current_time = event.time
        return_message = event.resolve()
        self.queue = self.queue[1:]
        self._stats[event.type]["resolved"] += 1
        if return_message["resolve_successful"]:
            self._stats[event.type]["resolved_successfully"] += 1
        return return_message

    def resolve_until(self, target_time):
        """Resolve events until `target_time` is reached.

        Parameters
        ----------
        target_time : scalar
            Resolve until current_time is this.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If `target_time` lies in the past.
        """
        if target_time < self.current_time:
            raise ValueError(
                "EventQueue.resolve_until cannot resolve to a time in the past."
            )
        while self.queue:
            event = self.queue[0]
            if event.time <= target_time:
                self.resolve_next_event()
            else:
                break
        self.current_time = target_time

    def advance_time(self, time_interval):
        """Helper method to manually advance time.

        Parameters
        ----------
        time_interval : int
            The amount of time that passes.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If an event is skipped during the `time_interval`.
        """
        self.current_time += time_interval
        if self.queue and self.queue[0].time < self.current_time:
            raise ValueError(
                "time_interval too large. Manual time advancing skipped an event. Time travel is not permitted."
            )

    def print_stats(self):
        """Print stats about the events scheduled and resolved so far.

        Returns
        -------
        None

        """
        for event_type, count_dict in self._stats.items():
            string_parts = [
                f"{event_type}:",
                f"{count_dict['scheduled']} scheduled",
                f"{count_dict['resolved']} resolved",
                f"{count_dict['resolved_successfully']} resolved successfully",
                f"{count_dict['removed']} removed",
            ]
            print("\n    ".join(string_parts))

    def remove_by_condition(self, condition):
        """Remove events from event queue if a condition is met.

        Removing means they will not be resolved and very importantly,
        their callbacks will not be triggered.

        Parameters
        ----------
        condition : callable
            This function will be called with the event as argument
            for every event in the queue. If it returns something Truthy,
            the event will be removed.

        Returns
        -------
        list[Event]
            All removed events.
        """
        events_to_remove = [event for event in self.queue if condition(event)]
        for event in events_to_remove:
            self.queue.remove(event)
            self._stats[event.type]["removed"] += 1

        return events_to_remove

    def add_recurring_filter(self, condition, filter_interval):
        """Add a condition to remove invalid events in a regular interval.

        The `remove_by_condition` method will be called with this condition
        after `filter_interval` events have been resolved using the `resolve_next_event`
        method.

        Parameters
        ----------
        condition : callable
            This function will be called with an event as argument.
            Should return True if the event should be removed from the queue.
        filter_interval : int
            The condition will be checked after `filter_interval` events have been resolved.

        Returns
        -------
        None

        """
        self._recurring_filters.append(
            {"condition": condition, "filter_interval": filter_interval, "counter": 0}
        )

    def add_event_type_callback(self, event_class, callback_func):
        """Add a callback to all events of a certain type.

        In terms of resolution order, the callback will be added
        after the callbacks that are already present when it is added
        the queue. For events that are already in the queue, the
        callbacks will be added after the ones that are already present
        when this method is called.

        Parameters
        ----------
        event_class : subclass of Event
            The callback will be added to all events that are instances of this class
            (or a subclass).
        callback_func : callables
            This function will be added to the list of callbacks of the specified events.
            This means it will be called with the return dictionary of the event's
            resolve method.

        Returns
        -------
        None

        """
        if not issubclass(event_class, Event):
            raise ValueError(
                f"{event_class} is not supported, because it is not a subclass of Event."
            )
        # add to existing
        for event in self.queue:
            if isinstance(event, event_class):
                event.add_callback(callback_func)
        # remember to add to newly scheduled events
        self._event_type_callbacks[event_class].append(callback_func)

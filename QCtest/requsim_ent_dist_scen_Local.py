import graphepp as gg
from GraphsReq import GraphsReq
import numpy as np
from requsim.world import World
from requsim.quantum_objects import (
    Station,
    MultiSource,
    MultiQubit,
    SchedulingSource,
    MultiSchedulingSourcewAsyncError,
    MultiSchedulingSource,
)
import requsim.libs.matrix as mat
from requsim.libs.aux_functions import distance
from requsim.tools.protocol import Protocol
from requsim.noise import NoiseChannel, NoiseModel
from requsim.events import LEP_Purifying_Event_graph, MultiSourceEvent
from requsim.tools.evaluation import standard_graph_state_evaluation
import pandas as pd
import matplotlib.pyplot as plt
from requsim.tools.noise_channels import w_noise_channel, z_noise_channel


def construct_white_noise_channel(error_prob):
    def white_noise_func(rho):
        return w_noise_channel(rho=rho, alpha=error_prob)

    return NoiseChannel(n_qubits=1, channel_function=white_noise_func)


def construct_dephasing_noise_channel(dephasing_time):
    def lambda_dp(t):
        return (1 - np.exp(-t / dephasing_time)) / 2

    def dephasing_noise_func(rho, t):
        return z_noise_channel(rho=rho, epsilon=lambda_dp(t))

    return NoiseChannel(n_qubits=1, channel_function=dephasing_noise_func)


class LEP_graph_protocol_scenario_2(Protocol):

    def __init__(
        self,
        graph_1,
        graph_2,
        error_loc,
        world=None,
        communication_speed=None,
        max_distance=None,
    ):
        if world is not None or communication_speed is not None:
            warn(
                "Initializing Protocol with setup-dependent arguments (like world) is no longer recommended "
                + "and may be deprecated in future versions. "
                + "Protocols should be initializeable without tying it to a specific scenario. "
                + "Use the setup method to pass scenario-dependent arguments instead.",
                FutureWarning,
                stacklevel=2,
            )
        self.time_list = []
        self.state_list = []
        self.communication_speed = communication_speed
        self.max_distance = max_distance
        self.graph_1 = graph_1
        self.graph_2 = graph_2
        self.error_loc = error_loc
        super().__init__(world=world)

    @property
    def data(self):
        return pd.DataFrame({"time": self.time_list, "state": self.state_list})

    def setup(self, world=None, communication_speed=None, max_distance=None):
        """
        create the sources and so on

        """
        if world is None:
            if self.world is None:
                raise ValueError(
                    "world is not specified. "
                    + "Must be provided either as part of the initialization (deprecated) or "
                    + "the setup methos (recommended)."
                )
            else:
                pass
        else:
            self.world = world
        if communication_speed is None:
            if self.communication_speed is None:
                raise ValueError(
                    "communication_speed is not specified. "
                    + "Must be provided either as part of the initialization (deprecated) or"
                    + "the setup method (recommended)."
                )
            else:
                pass
        else:
            self.communication_speed = communication_speed

        if max_distance is None:
            raise ValueError(
                "max_distance is not specified. "
                + "Must be provided as part of the setup method"
            )
        else:
            self.max_distance = max_distance

        stations = self.world.world_objects["Station"]
        assert len(stations) == self.graph_1.N
        if isinstance(stations[0].position, int):
            raise ValueError("position of stations should be in 2 dimensions")
        else:
            self.stations = stations

        sources = self.world.world_objects["Source"]
        assert len(sources) == 2
        self.graph_source_central = list(
            filter(lambda source: (source.label == "source_graph"), sources)
        )
        assert len(self.graph_source_central) == 1
        self.graph_source_central = self.graph_source_central[0]
        self.bell_source_central = list(
            filter(lambda source: source.label == "source_bell", sources)
        )
        assert len(self.bell_source_central) == 1
        self.bell_source_central = self.bell_source_central[0]

        assert callable(getattr(self.graph_source_central, "schedule_event", None))
        assert callable(getattr(self.bell_source_central, "schedule_event", None))

        # number of schedules pair needed?

    def _get_graph_state_groups(self):
        try:
            graph_states = list(
                filter(
                    lambda x: x.label == "source_graph-qubit",
                    self.world.world_objects[f"{self.graph_1.N}-qubit MultiQubit"],
                )
            )
        except KeyError:
            graph_states = []
        return graph_states

    def _graph_groups_scheduled(self):
        return list(
            filter(
                lambda event: (
                    isinstance(event, MultiSourceEvent)
                    and event.source.label == "source_graph"
                ),
                self.world.event_queue.queue,
            )
        )

    def _get_bell_state_groups(self):
        try:
            bell_states = list(
                filter(
                    lambda x: x.label == "source_bell-qubit",
                    self.world.world_objects[f"{self.graph_1.N}-qubit MultiQubit"],
                )
            )
        except KeyError:
            bell_states = []
        return bell_states

    def _get_bell_groups_scheduled(self):
        return list(
            filter(
                lambda event: (
                    isinstance(event, MultiSourceEvent)
                    and event.source.label == "source_bell"
                ),
                self.world.event_queue.queue,
            )
        )

    def _eval_graph_state(self, g):
        dists = []
        for i in range(self.graph_1.N):
            dists += [distance(self.graph_source_central, self.stations[i])]
            comm_distance = np.max(dists)
            comm_time = comm_distance / self.communication_speed

            self.time_list += [self.world.event_queue.current_time + comm_time]
            self.state_list += [g.state]
            return

    def check(self, message=None):
        """check current status and schedule new events.

        looks globally at the status of the whole 'world' and decides which events need to be scheduled.
        """
        graph_groups = self._get_graph_state_groups()
        num_graph = len(graph_groups)
        num_graph_scheduled = len(self._graph_groups_scheduled())
        bell_groups = self._get_bell_state_groups()
        num_bell = len(bell_groups)
        num_bell_scheduled = len(self._get_bell_groups_scheduled())
        # if no scheduled event and no ghz pair sent then send
        if message is not None:
            try:
                if message["is_successful"] is True:
                    return
                else:
                    return
            except KeyError:
                pass
            try:
                if message["unblocked_objects"] is not None:
                    for g in graph_groups:  # assume there is only one graph state
                        self._eval_graph_state(g)
                        for qbit in g.qubits:
                            qbit.destroy()
                    g.destroy()
            except KeyError:
                # do nothing
                pass

        if (
            num_graph + num_graph_scheduled < 1
        ):  # we need one copy of graph state for LEP protocol
            self.graph_source_central.schedule_event()
        if num_bell + num_bell_scheduled < 1:
            self.bell_source_central.schedule_event()

        # if graph state and auxillary are there start LEP protocol
        if num_graph == 1 and num_bell == 1:
            lep_event = LEP_Purifying_Event_graph(
                time=self.world.event_queue.current_time,
                multiqubits=graph_groups + bell_groups,
                graphs=[self.graph_1, self.graph_2],
                error_loc=self.error_loc,
                communication_time=self.max_distance / self.communication_speed,
            )
            self.world.event_queue.add_event(lep_event)


def run(w_noise, mem_noise, max_iter, graph, aux_graph, params, error_loc):
    C = params["COMMUNICATION_SPEED"]
    P_LINK = params["P_LINK"]
    LENGTH = params["LENGTH"]
    L_ATT = params["L_ATT"]

    def state_generation_graph(source):
        state = graph_1.rho
        w_channel = construct_white_noise_channel(w_noise)
        for i in range(graph.N):
            state = w_channel.apply_to(rho=state, qubit_indices=[i])

        # storage time for communication
        comm_distance = max(
            [
                distance(source, source.target_stations[i])
                for i in range(len(source.target_stations))
            ]
        )
        storage_time = 2 * comm_distance / C
        if station.memory_noise is not None:
            # only one state has memory error
            state = station.memory_noise.apply_to(
                rho=state, qubit_indices=[source.err_loc], t=storage_time
            )
        return state

    def state_generation_bell(source):
        # state = mat.phiplus @ mat.H(mat.phiplus) #for pk function, we need to replace mat.I with mat.x0 @ mat.H(mat.x0)
        state = graph_2.rho
        w_channel = construct_white_noise_channel(w_noise)
        state = w_channel.apply_to(rho=state, qubit_indices=[source.err_loc])

        comm_distance = max(
            [
                distance(source, source.target_stations[i])
                for i in range(len(source.target_stations))
            ]
        )
        storage_time = 2 * comm_distance / C
        state = station.memory_noise.apply_to(
            rho=state, qubit_indices=[source.err_loc], t=storage_time
        )
        return state

    def time_distribution_graph(source):
        comm_distance = max(
            [
                distance(source, source.target_stations[i])
                for i in range(len(source.target_stations))
            ]
        )
        trial_time = 2 * comm_distance / C
        eta = P_LINK * np.exp(-comm_distance / L_ATT)
        num_trials = np.random.geometric(
            eta**graph.N
        )  # change here in terms of how many stations we have
        time_taken = num_trials * trial_time
        return time_taken

    def time_distribution_bell(source):
        comm_distance = max(
            [
                distance(source, source.target_stations[i])
                for i in range(len(source.target_stations))
            ]
        )
        trial_time = 2 * comm_distance / C
        eta = P_LINK * np.exp(-comm_distance / L_ATT)
        num_trials = np.random.geometric(
            eta**2
        )  # only need **2 because we are only sending to two stations
        time_taken = num_trials * trial_time
        return time_taken

    world = World()

    # creating stations
    radiants = np.linspace(0, 2 * np.pi, graph.N + 1)
    stations = []
    for i in range(graph.N):
        station = Station(
            world=world,
            position=np.array(
                [LENGTH * np.cos(radiants[i]), LENGTH * np.sin(radiants[i])]
            ),
            memory_noise=construct_dephasing_noise_channel(mem_noise),
        )
        stations += [station]

    source_graph = MultiSchedulingSourcewAsyncError(
        world=world,
        position=np.array([0, 0]),
        target_stations=stations,
        time_distribution=time_distribution_graph,
        state_generation=state_generation_graph,
        err_loc=error_loc[0],
        label="source_graph",
    )

    source_bell = MultiSchedulingSourcewAsyncError(
        world=world,
        position=np.array([0, 0]),
        target_stations=stations,
        time_distribution=time_distribution_bell,
        state_generation=state_generation_bell,
        err_loc=error_loc[0],
        label="source_bell",
    )

    protocol = LEP_graph_protocol_scenario_2(
        graph_1=graph, graph_2=aux_graph, error_loc=[0, error_loc[0]]
    )
    protocol.setup(world=world, communication_speed=C, max_distance=LENGTH)

    current_message = None
    while len(protocol.time_list) < max_iter:
        protocol.check(message=current_message)
        current_message = world.event_queue.resolve_next_event()

    return protocol


if __name__ == "__main__":
    params = {
        "P_LINK": 0.80,
        "LENGTH": 20e3,
        "COMMUNICATION_SPEED": 2e8,
        "L_ATT": 22e3,
    }

    error_loc = [1]
    graph_1 = GraphsReq(
        N=4,
        E=[
            (0, 1),
            (0, 2),
            (0, 3),
        ],
        sets=[[0], [1, 2, 3]],
    )

    graph_2 = GraphsReq(
        N=4,
        E=[(0, loc) for loc in error_loc],
    )
    # white_noise_list = np.linspace(0.6, 1,num=2)
    # mem_noise_list = np.linspace(10e-2, 2, num=2)
    white_noise_list = [0.8]
    mem_noise_list = [0.8]
    max_iter = 10
    raw_data = [
        run(
            w_noise=w_noise,
            mem_noise=mem_noise,
            graph=graph_1,
            aux_graph=graph_2,
            max_iter=max_iter,
            params=params,
            error_loc=error_loc,
        ).data
        for mem_noise in mem_noise_list
        for w_noise in white_noise_list
    ]
    results_list = [
        standard_graph_state_evaluation(data_frame=df, graph=graph_1, option="comp")
        for df in raw_data
    ]
    index = pd.MultiIndex.from_product(
        [mem_noise_list, white_noise_list], names=["mem_noise", "white_noise"]
    )

    results = pd.DataFrame(
        data=results_list,
        index=index,
        columns=[
            "raw_rate",
            "fidelity",
            "fidelity_std_err",
            "key_per_time",
            "key_per_time_std_err",
            "e_x",
            "e_z",
            "vote_rate",
        ],
    )
    print(results)
    fig, ax = plt.subplots()
    X, Y = np.meshgrid(white_noise_list, mem_noise_list)
    ax.pcolormesh(
        X, Y, results.values[:, 1].reshape(len(mem_noise_list), len(white_noise_list))
    )
    # plt.savefig("../images/pcolormesh2.png")

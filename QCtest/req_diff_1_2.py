import faulthandler, sys

faulthandler.enable()
print(f"[debug] faulthandler enabled, pid={__import__('os').getpid()}", file=sys.stderr)
from requsim_ent_measure import Measure_Scenario as TCP1, run as run_1
from requsim_ent_dist_tcp import TCP_Purification as TCP2, run as run_2
from GraphsReq import GraphsReq
from requsim.tools.evaluation import standard_graph_state_evaluation
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import LogFormatterMathtext
import duckdb
import sys
from itertools import product
import time

# P_LINK_LIST = np.logspace(0, -4, num=5, base=np.e)
# P_LINK_LIST = [0.8]
# LENGTH_LIST = [1e3, 2e3, 5e3, 10e3, 20e3, 50e3 ,...]

# N_LIST = [4, 6, 8]
# cutoff_times = [] (protokoll abhängig optimierung für alle möglichen punkte) (repräsentatives Beispiel)


# c_line_arg = int(sys.argv[1])
# arg_tuples = list(product(N_LIST, P_LINK_LIST, LENGTH_LIST))
# P_LINK = arg_tuples[c_line_arg][1]
# LENGTH = arg_tuples[c_line_arg][2]
# g_size = arg_tuples[c_line_arg][0]

# print(P_LINK, LENGTH, g_size)

size_w_noise = 20
size_mem_noise = 20
c_line_arg = int(sys.argv[1])
P_LINK = 0.8
LENGTH = 60e3
g_size = 4
params = {
    "P_LINK": P_LINK,
    "LENGTH": LENGTH,
    "COMMUNICATION_SPEED": 2e8,
    "L_ATT": 22e3,
    "CUTOFF": None,
}
graph = GraphsReq(
    N=g_size,
    E=[(0, i) for i in range(1, g_size)],
    sets=[[i for i in range(1, g_size)], [0]],
)

white_noise_list = np.linspace(0.6, 1, num=size_w_noise)
mem_noise_list = np.logspace(-3, 1, num=size_mem_noise, base=2)
w_noise_ind = c_line_arg // size_w_noise
mem_noise_ind = c_line_arg % size_mem_noise
# error_list = list(product(white_noise_list, mem_noise_list))
max_iter = 10000

# w_noise = error_list[c_line_arg][0]
w_noise = white_noise_list[w_noise_ind]
# mem_noise = error_list[c_line_arg][1]
mem_noise = mem_noise_list[mem_noise_ind]
if c_line_arg % size_w_noise == 0:
    raw_data_1 = [
        run_1(
            w_noise=w_noise,
            graph=graph,
            max_iter=max_iter,
            params=params,
        ).data
        # for w_noise in white_noise_list
        # for mem_noise in mem_noise_list
    ]
    result_list_1 = [
        standard_graph_state_evaluation(data_frame=df, graph=graph, option="comp")
        for df in raw_data_1
    ]

raw_data_2 = [
    run_2(
        w_noise=w_noise,
        mem_noise=mem_noise,
        graph=graph,
        max_iter=max_iter,
        params=params,
    ).data
    # for w_noise in white_noise_list
    # for mem_noise in mem_noise_list
]
result_list_2 = [
    standard_graph_state_evaluation(data_frame=df, graph=graph, option="comp")
    for df in raw_data_2
]

index = pd.MultiIndex.from_product(
    [[mem_noise], [w_noise]], names=["mem_noise", "white_noise"]
)
# index = white_noise_list
if c_line_arg % size_w_noise == 0:
    results_1 = pd.DataFrame(
        data=result_list_1,
        index=[w_noise],
        # index = index,
        columns=[
            "raw_rate",
            "fidelity",
            "fidelity_std_err",
            "key_per_time",
            "key_per_time_std_err",
            "e_x",
            "e_z",
            "max_vote_rate",
        ],
    )
results_2 = pd.DataFrame(
    data=result_list_2,
    index=index,
    columns=[
        "raw_rate",
        "fidelity",
        "fidelity_std_err",
        "key_per_time",
        "key_per_time_std_err",
        "e_x",
        "e_z",
        "max_vote_rate",
    ],
)


# X, Y = np.meshgrid(white_noise_list, mem_noise_list)
# fig, ax = plt.subplots()
# Z = (
#     (
#         results_2.values[:, 1]
#         - (
#             results_1.values[:, 1]
#             .reshape(1, len(white_noise_list))
#             .repeat(len(mem_noise_list), axis=1)
#         )
#     )
#     .reshape(len(mem_noise_list), len(white_noise_list))
#     .transpose()
# )

# # Z = (results_2.values[:,1]-results_1.values[:,1]).reshape(len(mem_noise_list), len(white_noise_list))
# norm = TwoSlopeNorm(vmin=np.min(Z), vcenter=0, vmax=np.max(Z))
# mesh = ax.pcolormesh(X, Y, Z, cmap="PuOr", norm=norm)
# ax.set_yscale("log")
# ax.yaxis.set_major_formatter(LogFormatterMathtext(base=2))
# # ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))
# ax.set_xlabel(r"white-noise parameter $p_w$", labelpad=9)
# ax.set_ylabel(r"dephasing time $T_{\text{dp}}$ [$s$]", labelpad=10)
# cbar = fig.colorbar(mesh, ax=ax)
# cbar.set_label(r"difference of fidelity $F_{athrm{diff}}$", labelpad=11)
# plt.savefig(
#     f"../images/diffW/diffW_size{g_size}_{P_LINK}_{LENGTH/10e3}km.png",
#     bbox_inches="tight",
# )
if c_line_arg % size_w_noise == 0:
    results_1 = results_1.reset_index().rename(columns={"index": "white_noise"})
    results_1["P_LINK"] = P_LINK
    results_1["LENGTH"] = LENGTH
    results_1["N"] = g_size

results_2 = results_2.reset_index()
results_2["P_LINK"] = P_LINK
results_2["LENGTH"] = LENGTH
results_2["N"] = g_size

print(results_1)
print(results_2)
# for multiple processes trying to write database

# import fcntl, time

# db_path = "data/run_test.db"


if c_line_arg % size_w_noise == 0:
    con = duckdb.connect()
    con.execute("CREATE TABLE result AS SELECT * from results_1")
    con.execute(
        f"COPY result TO 'data/diffW_scen_1/output_{c_line_arg}.parquet' (FORMAT PARQUET)"
    )
    con.close()

con = duckdb.connect()
con.execute("CREATE TABLE result AS SELECT * from results_2")
con.execute(
    f"COPY result TO 'data/diffW_scen_2/output_{c_line_arg}.parquet' (FORMAT PARQUET)"
)
con.close()
# def locked_connect(timeout=300):
#     lock_fd = open(db_path + ".lock", "w")
#     deadline = time.time() + timeout
#     delay = 0.05
#     while True:
#         try:
#             fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
#             break
#         except BlockingIOError:
#             if time.time() > deadline:
#                 lock_fd.close()
#                 raise TimeoutError("Lock timeout")
#             time.sleep(delay)
#             delay = min(delay + np.random.uniform() * 0.05, 1)
#     return lock_fd, duckdb.connect(db_path)


# def release(lock_fd, con):
#     try:
#         con.close()
#     finally:
#         fcntl.flock(lock_fd, fcntl.LOCK_UN)
#         lock_fd.close()


# lock_fd, con = locked_connect()
# try:
#     con.execute("INSERT INTO diffW_scen_1 BY NAME SELECT * from results_1")
#     con.execute("INSERT INTO diffW_scen_2 BY NAME SELECT * from results_2")
# finally:
#     release(lock_fd, con)

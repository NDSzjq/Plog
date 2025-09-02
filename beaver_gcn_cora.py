import math
import random
import networkx as nx
import time
import os
from sklearn.utils import shuffle
from sklearn.preprocessing import LabelEncoder
import cupy as cp
import numpy as np


cp.set_printoptions(threshold=cp.inf)


def split(W, L, sL=0):
    X0 = cp.random.randint(0, 1 << (L - 1), W.shape, dtype=cp.int64)
    X1 = (W * (2**sL) // 1).astype(cp.int64) - X0
    X1 = cp.array(X1, dtype=cp.uint64)
    X0 = cp.array(X0, dtype=cp.uint64)

    return X0, X1


def beaver_mm(A0, B0, A1, B1, triple0, triple1, L):
    """
    安全计算矩阵乘积 C = A @ B，其中 A = A0 + A1, B = B0 + B1
    triple0 / triple1: 分别为两方的 beaver triples share，用于矩阵乘法
    triple = (a, b, c)，其中 c = a @ b

    返回：两方的输出 share C0, C1
    """
    start = time.time()
    a0, b0, c0 = triple0
    a1, b1, c1 = triple1

    # 每方本地计算 ΔA, ΔB 的 share
    delta_A0 = A0 - a0
    delta_B0 = B0 - b0
    delta_A1 = A1 - a1
    delta_B1 = B1 - b1

    # 模拟通信：交换 ΔA, ΔB，然后重构 ΔA, ΔB
    Delta_A = delta_A0 + delta_A1  # shape: m x k
    Delta_B = delta_B0 + delta_B1  # shape: k x n

    # Party 0 的输出：多加 Delta_A @ Delta_B
    C0 = c0 + Delta_A @ b0 + a0 @ Delta_B + Delta_A @ Delta_B

    # Party 1 的输出：无 Delta_A @ Delta_B
    C1 = c1 + Delta_A @ b1 + a1 @ Delta_B

    online_comm = (delta_A0.size + delta_B0.size + delta_A1.size + delta_B1.size) * L

    online_time = time.time() - start

    # offline_comm, online_comm, online_time
    cost = cp.array([0.0, 0.0, 0.0, 0.0])
    cost[1] += online_comm
    cost[2] += online_time
    cost[3] += 1

    return C0, C1, cost


def generate_matmul_beaver_triple(m, k, n, L):
    """
    为矩阵乘法生成一组 Beaver Triple：a, b, c = a @ b
    并返回两方的 share。
    """
    field_size = 1 << L
    a = cp.random.randint(0, field_size, size=(m, k), dtype=cp.uint64)
    b = cp.random.randint(0, field_size, size=(k, n), dtype=cp.uint64)
    c = a @ b

    # 随机 share
    a0 = cp.random.randint(0, field_size, size=(m, k), dtype=cp.uint64)
    b0 = cp.random.randint(0, field_size, size=(k, n), dtype=cp.uint64)
    c0 = cp.random.randint(0, field_size, size=(m, n), dtype=cp.uint64)

    a1 = a - a0
    b1 = b - b0
    c1 = c - c0

    offline_comm = (m * k + k * n + m * n) * L
    # offline_comm, online_comm, online_time
    cost = cp.array([0.0, 0.0, 0.0, 0.0])
    cost[0] += offline_comm

    return (a0, b0, c0), (a1, b1, c1), cost


def reveal(C0, C1, L, sL=0):
    # 将 cupy 数组转为 numpy 数组

    # re = C0 + C1

    if "cupy" in str(type(C0)):
        C0 = C0.get()
    if "cupy" in str(type(C1)):
        C1 = C1.get()

    # 转为 Python int（object）
    re = (C0.astype(object) + C1.astype(object)) % (1 << L)

    modulus = 1 << L
    half_modulus = 1 << (L - 1)

    # print(re >= half_modulus)

    # 如果大于等于 2^{L-1}，减去 2^L 得到负数（模拟有符号溢出）
    re = np.where(re >= half_modulus, re - modulus, re)

    # 步骤3：右移（除以 2^sL）
    re = np.array(re, dtype=object) / (1 << sL)

    return cp.asarray(re.astype(cp.float64))


def extend(X, sL):
    return cp.array((X * (2**sL)) // 1, dtype=cp.uint64)


def generate_correlated_randomness_matrix(shape, L, sL):
    """生成形状为shape的相关随机数对 (r, r >> s)，以共享形式返回"""
    r = cp.random.randint(0, 1 << L, size=shape, dtype=cp.uint64)
    r_trunc = r >> sL

    r0, r1 = split(r, L)
    r_trunc0, r_trunc1 = split(r_trunc, L)
    offline_comm = 2 * r.size * L
    # offline_comm, online_comm, online_time
    cost = cp.array([0.0, 0.0, 0.0, 0.0])
    cost[0] += offline_comm

    return (r0, r1), (r_trunc0, r_trunc1), cost


def secure_trunc_matrix(x0, x1, r0, r1, r_trunc0, r_trunc1, L, sL):
    # offline_comm, online_comm, online_time
    cost = cp.array([0.0, 0.0, 0.0, 0.0])
    """矩阵级安全截断"""
    # Step 1: 加掩码

    start = time.time()
    z0 = x0 + r0
    z1 = x1 + r1

    # Step 2: 重构 z
    z = z0 + z1

    # Step 3: 本地截断 z
    z_trunc = z >> sL

    # Step 4: 去除 r >> s 的共享
    y0 = z_trunc - r_trunc0
    y1 = -r_trunc1

    online_time = time.time() - start
    online_comm = x0.size * L

    cost[1] += online_comm
    cost[2] += online_time
    cost[3] += 1

    return y0, y1, cost


# This function not scure and can be implemented through the security phase protocol in other frameworks.
def truncation(A0, A1, L, sL):
    # offline_comm, online_comm, online_time
    cost = cp.array([0.0, 0.0, 0.0, 0.0])
    (r0, r1), (r_trunc0, r_trunc1), in_cost = generate_correlated_randomness_matrix(
        A0.shape, L, sL
    )
    cost += in_cost
    SA0, SA1, in_cost = secure_trunc_matrix(A0, A1, r0, r1, r_trunc0, r_trunc1, L, sL)
    cost += in_cost

    return SA0, SA1, cost


def mpc_softmax(X0, X1, rd, L, sL):
    # offline_comm, online_comm, online_time
    cost = cp.array([0.0, 0.0, 0.0, 0.0])

    fr = extend(1 / rd, sL)

    X0 = fr * X0  # 2
    X1 = fr * X1
    X0, X1, in_cost = truncation(X0, X1, L, sL)  # 1
    cost += in_cost

    num = X0.shape[1]

    G0 = extend(cp.ones(X0.shape) / num, sL)  # 1

    G1 = cp.zeros(X0.shape, dtype=cp.uint64)

    for r in range(rd):
        O0, O1, cost = mpc_hadamard_product(X0, X1, G0, G1, L, sL)  # 2
        cost += in_cost

        Q0 = cp.sum(O0, axis=1, keepdims=True) * cp.ones(num, dtype=cp.uint64)  # 1
        Q1 = cp.sum(O1, axis=1, keepdims=True) * cp.ones(num, dtype=cp.uint64)

        T0, T1, in_cost = mpc_hadamard_product(Q0, Q1, G0, G1, L, sL)  # 2
        cost += in_cost

        DOT0 = O0 - T0  # 1
        DOT1 = O1 - T1
        G0 = G0 + DOT0  # 1
        G1 = G1 + DOT1

    return G0, G1, cost


def mpc_relu(X0, X1, L, sL):
    # offline_comm, online_comm, online_time
    cost = cp.array([0.0, 0.0, 0.0, 0.0])

    start = time.time()
    F0 = extend(0.1992, sL * 2)  # 1
    F1 = extend(0.5002, sL)
    F2 = extend(0.1997, sL)
    online_comm = 0

    S0, S1, in_cost = mpc_hadamard_product(X0, X1, X0, X1, L, sL)  # 2
    cost += in_cost

    # S0 = S0 + X0
    # S1 = S1 + X1

    S0 = X0 * F1 + S0 * F2
    S1 = F0 + X1 * F1 + S1 * F2

    # S0 * F2 + (X0 * F4)  # 2
    # S1 = S1 * F2 + (X1 * F4)
    S0, S1, in_cost = truncation(S0, S1, L, sL)
    cost += in_cost
    online_time = time.time() - start
    cost[2] += online_time

    return S0, S1, cost


def mpc_hadamard_product(A0, A1, B0, B1, L, sL):
    """
    安全计算 A ∘ B（逐元素乘法），输出两个 share: C0, C1
    """
    # offline_comm, online_comm, online_time
    cost = cp.array([0.0, 0.0, 0.0, 0.0])

    triples, in_cost = generate_beaver_triples(A0.shape, length)
    cost += in_cost

    start = time.time()
    field = 2**L
    (U0, U1), (V0, V1), (W0, W1) = triples

    d0 = A0 - U0
    d1 = A1 - U1
    e0 = B0 - V0
    e1 = B1 - V1

    d = d0 + d1
    e = e0 + e1

    C0 = W0 + d * V0 + e * U0 + d * e
    C1 = W1 + d * V1 + e * U1

    online_comm = (d0.size + d1.size + e0.size + e1.size) * L
    cost[1] += online_comm
    online_time = time.time() - start
    cost[2] += online_time
    cost[3] += 1

    C0, C1, in_cost = truncation(C0, C1, L, sL)  # 1
    cost += in_cost

    return C0, C1, cost


def generate_beaver_triples(shape, L):
    """
    为 Hadamard product 生成 Beaver Triples：U, V, W = U * V
    """
    # offline_comm, online_comm, online_time
    cost = cp.array([0.0, 0.0, 0.0, 0.0])
    field = 2**L
    U = cp.random.randint(0, field, shape, dtype=cp.uint64)
    V = cp.random.randint(0, field, shape, dtype=cp.uint64)
    W = U * V

    U0 = cp.random.randint(0, field, shape, dtype=cp.uint64)
    V0 = cp.random.randint(0, field, shape, dtype=cp.uint64)
    W0 = cp.random.randint(0, field, shape, dtype=cp.uint64)

    U1 = U - U0
    V1 = V - V0
    W1 = W - W0

    offline_comm = (U1.size + V1.size + W1.size) * L

    cost[0] += offline_comm

    return ((U0, U1), (V0, V1), (W0, W1)), cost


def secure_drelu(X0, X1, L, sL):
    # offline_comm, online_comm, online_time
    cost = cp.array([0.0, 0.0, 0.0, 0.0])

    DF0 = extend(0.5002, sL * 2)
    DF1 = extend(0.1997 * 2, sL)

    DS0 = DF1 * X0
    DS1 = DF0 + DF1 * X1

    DS0, DS1, in_cost = truncation(DS0, DS1, L, sL)
    cost += in_cost
    return DS0, DS1, cost


# 激活函数
def relu(x):
    return cp.maximum(0, x)


def relu_derivative(x):
    return (x > 0).astype(float)


def softmax(x):
    exps = cp.exp(x - cp.max(x, axis=1, keepdims=True))
    return exps / cp.sum(exps, axis=1, keepdims=True)


# 损失函数
def cross_entropy(pred, labels):
    n = pred.shape[0]
    correct = pred[cp.arange(n), labels]
    return -cp.mean(cp.log(correct + 1e-10))


# 图邻接矩阵归一化
def normalize_adj(A):
    A = A + cp.eye(A.shape[0])
    D_inv_sqrt = cp.diag(1.0 / cp.sqrt(cp.sum(A, axis=1)))
    return D_inv_sqrt @ A @ D_inv_sqrt


def one_hot(labels, num_classes):
    return cp.eye(num_classes)[labels]


def encode_label(labels):
    label_encoder = LabelEncoder()
    labels = label_encoder.fit_transform(labels)
    # labels = to_categorical(labels)
    return labels, label_encoder.classes_


def read_data():
    all_data = []
    all_edges = []
    for root, dirs, files in os.walk("./cora"):
        for file in files:
            if ".content" in file:
                with open(os.path.join(root, file), "r") as f:
                    all_data.extend(f.read().splitlines())
            elif "cites" in file:
                with open(os.path.join(root, file), "r") as f:
                    all_edges.extend(f.read().splitlines())

    # parse the data
    labels = []
    nodes = []
    X = []

    for i, data in enumerate(all_data):
        elements = data.split("\t")
        labels.append(elements[-1])
        X.append(elements[1:-1])
        nodes.append(elements[0])

    X = cp.array(X, dtype=cp.uint64)

    # parse the edge
    edge_list = []
    for edge in all_edges:
        e = edge.split("\t")
        edge_list.append((e[0], e[1]))

    num_classes = len(set(labels))

    # # Shuffle the data because the raw data is ordered based on the label
    # random_state = 12
    # all_data = shuffle(all_data, random_state=random_state)

    # build the graph
    G = nx.Graph()
    G.add_nodes_from(nodes)
    G.add_edges_from(edge_list)

    # obtain the adjacency matrix (A)
    A = nx.adjacency_matrix(G)
    A = cp.asarray(A.toarray(), dtype=cp.uint64)
    # A_hat = normalize_adj(A)

    labels_encoded, classes = encode_label(labels)

    Y = cp.array(labels_encoded, dtype=cp.uint64)

    return X, A, Y


def mpc_beaver_mm(A0, B0, A1, B1, L, sL):
    # offline_comm, online_comm, online_time
    cost = cp.array([0.0, 0.0, 0.0, 0.0])
    bt0, bt1, in_cost = generate_matmul_beaver_triple(
        A0.shape[0], A0.shape[1], B0.shape[1], L
    )
    cost += in_cost
    C0, C1, in_cost = beaver_mm(A0, B0, A1, B1, bt0, bt1, L)  # 2
    cost += in_cost
    C0, C1, in_cost = truncation(C0, C1, length, sL)  # 1
    cost += in_cost

    return C0, C1, cost


if __name__ == "__main__":
    X, A, Y = read_data()
    N = X.shape[0]  # the number of nodes
    F = X.shape[1]  # the size of node features

    length = 64
    scale_length = 15
    hidden_dim = 16
    softmax_rd = 8
    num_classes = 7
    iterations = 300
    lr = 0.5

    num_nodes = N
    num_train = 140
    num_val = 500
    num_test = 1000

    random_state = 12
    cp.random.seed(random_state)

    perm = cp.random.permutation(num_nodes)

    train_mask = cp.zeros(num_nodes, dtype=bool)
    val_mask = cp.zeros(num_nodes, dtype=bool)
    test_mask = cp.zeros(num_nodes, dtype=bool)

    train_mask[perm[:num_train]] = True
    val_mask[perm[num_train : num_train + num_val]] = True
    test_mask[perm[num_train + num_val : num_train + num_val + num_test]] = True

    limit1 = cp.sqrt(6.0 / (F + hidden_dim))
    W1 = cp.random.uniform(-limit1, limit1, size=(F, hidden_dim))
    limit2 = cp.sqrt(6.0 / (num_classes + hidden_dim))
    W2 = cp.random.uniform(-limit2, limit2, size=(hidden_dim, num_classes))

    A_hat = normalize_adj(A)

    Y_onehot = one_hot(Y, num_classes)

    Y0, Y1 = split(Y_onehot, length, scale_length)

    SM0, SM1 = split(A_hat, length, scale_length)
    X0, X1 = split(X, length, scale_length)

    W10, W11 = split(W1, length, scale_length)
    W20, W21 = split(W2, length, scale_length)

    for epoch in range(1):
        # offline_comm, online_comm, online_time

        iteration_cost = cp.array([0.0, 0.0, 0.0, 0.0])

        # forward propagation
        A0, A1, cost = mpc_beaver_mm(X0, W10, X1, W11, length, scale_length)
        iteration_cost += cost

        Z10, Z11, cost = mpc_beaver_mm(SM0, A0, SM1, A1, length, scale_length)
        iteration_cost += cost
        # print(reveal(Z10, Z11, length, scale_length)[0])

        H10, H11, cost = mpc_relu(Z10, Z11, length, scale_length)  # 1
        iteration_cost += cost

        # print(reveal(H10, H11, length, scale_length)[0])

        A0, A1, cost = mpc_beaver_mm(H10, W20, H11, W21, length, scale_length)
        iteration_cost += cost

        Z20, Z21, cost = mpc_beaver_mm(SM0, A0, SM1, A1, length, scale_length)
        iteration_cost += cost

        Out0, Out1, cost = mpc_softmax(Z20, Z21, softmax_rd, length, scale_length)  # 1
        iteration_cost += cost

        # Out = reveal(Out0, Out1, length, scale_length)
        # print(Out[0])
        # acc = cp.mean(cp.argmax(Out, axis=1) == Y)
        # loss = cross_entropy(Out, Y)
        # print(f"Loss={loss:.4f}, Acc={acc:.4f}")

        fn = extend((1 / num_train), scale_length)  # 1

        dZ20 = cp.zeros_like(Out0)
        dZ21 = cp.zeros_like(Out1)

        # dZ2[train_mask] = (out[train_mask] - Y_onehot[train_mask]) / len(train_mask)

        dZ20[train_mask] = fn * (Out0[train_mask] - Y0[train_mask])
        dZ21[train_mask] = fn * (Out1[train_mask] - Y1[train_mask])
        dZ20, dZ21, cost = truncation(dZ20, dZ21, length, scale_length)
        iteration_cost += cost

        A0, A1, cost = mpc_beaver_mm(SM0.T, dZ20, SM1.T, dZ21, length, scale_length)
        iteration_cost += cost

        dW20, dW21, cost = mpc_beaver_mm(H10.T, A0, H11.T, A1, length, scale_length)
        iteration_cost += cost

        dH10, dH11, cost = mpc_beaver_mm(dZ20, W20.T, dZ21, W21.T, length, scale_length)
        iteration_cost += cost

        DR0, DR1, cost = secure_drelu(Z10, Z11, length, scale_length)  # 1
        iteration_cost += cost

        dZ10, dZ11, cost = mpc_hadamard_product(
            dH10, dH11, DR0, DR1, length, scale_length
        )  # 2
        iteration_cost += cost

        A0, A1, cost = mpc_beaver_mm(SM0.T, dZ10, SM1.T, dZ11, length, scale_length)
        iteration_cost += cost

        dW10, dW11, cost = mpc_beaver_mm(X0.T, A0, X1.T, A1, length, scale_length)
        iteration_cost += cost

        #     # print(reveal(W10, W11, length, scale_length)[0][0])

        flr = extend(lr, scale_length)  # 1
        A0 = flr * dW10
        A1 = flr * dW11
        dW10, dW11, cost = truncation(A0, A1, length, scale_length)  # 1
        iteration_cost += cost
        A0 = flr * dW20
        A1 = flr * dW21
        dW20, dW21, cost = truncation(A0, A1, length, scale_length)  # 1
        iteration_cost += cost

        W10 = W10 - dW10
        W11 = W11 - dW11

        W20 = W20 - dW20
        W21 = W21 - dW21

        if epoch % 10 == 0:
            W1 = reveal(W10, W11, length, scale_length)
            W2 = reveal(W20, W21, length, scale_length)
            test_X = cp.zeros_like(X)
            test_X[test_mask] = X[test_mask]
            Z1 = A_hat @ test_X @ W1  # 第一层
            H1 = relu(Z1)  # 激活
            Z2 = A_hat @ H1 @ W2  # 第二层
            out = softmax(Z2)  # 输出概率

            # ---- 损失计算 ----
            loss = cross_entropy(out[test_mask], Y[test_mask])

            acc = cp.mean(cp.argmax(out[test_mask], axis=1) == Y[test_mask])
            print(f"Epoch {epoch}: Loss={loss:.4f}, Acc={acc:.4f}")

        print("offline communication:" + str(iteration_cost[0] / 1024 / 1024 / 8))
        print("online communication:" + str(iteration_cost[1] / 1024 / 1024 / 8))
        print("online time:" + str(iteration_cost[2]))
        print("communication round:" + str(iteration_cost[3]))

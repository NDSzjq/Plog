import torch
from torch_geometric.datasets import Planetoid
from torch_geometric.utils import to_scipy_sparse_matrix
from sklearn.preprocessing import LabelEncoder

import cupy as cp
from cupyx.scipy.sparse import coo_matrix

cp.set_printoptions(threshold=cp.inf)


def relu(x):
    return cp.maximum(0, x)


def relu_derivative(x):
    return (x > 0).astype(float)


def softmax(x):
    exps = cp.exp(x - cp.max(x, axis=1, keepdims=True))
    return exps / cp.sum(exps, axis=1, keepdims=True)


def cross_entropy(pred, labels):
    n = pred.shape[0]
    correct = pred[cp.arange(n), labels]
    return -cp.mean(cp.log(correct + 1e-10))


def one_hot(labels, num_classes):
    return cp.eye(num_classes)[labels]


def normalize_adj_sparse(A):
    A = A + coo_matrix(cp.eye(A.shape[0]))
    deg = cp.array(A.sum(axis=1)).flatten()
    deg_inv_sqrt = 1.0 / cp.sqrt(deg + 1e-10)
    D_inv_sqrt = coo_matrix(
        (deg_inv_sqrt, (cp.arange(len(deg_inv_sqrt)), cp.arange(len(deg_inv_sqrt)))),
        shape=A.shape,
    )
    return D_inv_sqrt @ A @ D_inv_sqrt


def train_gcn_sparse(
    A_sparse,
    X,
    Y,
    train_mask,
    test_mask,
    hidden_dim=16,
    num_classes=6,
    epochs=200,
    lr=0.5,
):
    N, F = X.shape

    limit1 = cp.sqrt(6.0 / (F + hidden_dim))
    W1 = cp.random.uniform(-limit1, limit1, size=(F, hidden_dim))
    limit2 = cp.sqrt(6.0 / (hidden_dim + num_classes))
    W2 = cp.random.uniform(-limit2, limit2, size=(hidden_dim, num_classes))
    A_hat = normalize_adj_sparse(A_sparse)

    for epoch in range(epochs):
        Z1 = A_hat @ X @ W1

        H1 = relu(Z1)
        Z2 = A_hat @ H1 @ W2

        out = softmax(Z2)

        Y_onehot = one_hot(Y, num_classes)
        dZ2 = cp.zeros_like(out)
        dZ2[train_mask] = (out[train_mask] - Y_onehot[train_mask]) / cp.sum(train_mask)

        dW2 = H1.T @ (A_hat.T @ dZ2)

        dH1 = dZ2 @ W2.T

        dZ1 = dH1 * relu_derivative(Z1)

        dW1 = X.T @ (A_hat.T @ dZ1)

        W1 -= lr * dW1
        W2 -= lr * dW2

        if epoch % 10 == 0:
            test_X = cp.zeros_like(X)
            test_X[test_mask] = X[test_mask]
            Z1 = A_hat @ test_X @ W1
            H1 = relu(Z1)
            Z2 = A_hat @ H1 @ W2
            out = softmax(Z2)
            loss = cross_entropy(out[test_mask], Y[test_mask])
            acc = cp.mean(cp.argmax(out[test_mask], axis=1) == Y[test_mask])
            print(f"Epoch {epoch}: Loss={loss:.4f}, Acc={acc:.4f}")

    return W1, W2


# ------------------ 数据加载部分 ------------------

dataset = Planetoid(root="./data", name="PubMed")
data = dataset[0]

# 特征矩阵
X = cp.array(data.x.numpy(), dtype=cp.float32)

# 标签
Y = cp.array(data.y.numpy(), dtype=cp.int32)
num_classes = int(Y.max().item()) + 1

# 稀疏邻接矩阵
A_cpu = to_scipy_sparse_matrix(data.edge_index).tocoo()
A_sparse = coo_matrix(
    (cp.array(A_cpu.data), (cp.array(A_cpu.row), cp.array(A_cpu.col))),
    shape=A_cpu.shape,
)

# ------------------ 划分训练 / 测试 ------------------

num_nodes = X.shape[0]
num_train = 100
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


# ------------------ 训练 GCN 模型 ------------------


W1, W2 = train_gcn_sparse(
    A_sparse,
    X,
    Y,
    train_mask,
    test_mask,
    hidden_dim=16,
    num_classes=num_classes,
    epochs=1000,
    lr=0.5,
)

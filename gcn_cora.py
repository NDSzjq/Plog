import cupy as cp
import os
from sklearn.utils import shuffle
import networkx as nx
from sklearn.preprocessing import LabelEncoder

cp.set_printoptions(threshold=cp.inf)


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


def one_hot(labels, num_classes):
    return cp.eye(num_classes)[labels]


# 图邻接矩阵归一化
def normalize_adj(A):
    A = A + cp.eye(A.shape[0])
    D_inv_sqrt = cp.diag(1.0 / cp.sqrt(cp.sum(A, axis=1)))
    return D_inv_sqrt @ A @ D_inv_sqrt


def mse_loss(pred, labels):
    """
    pred: numpy array of shape (n, num_classes), predicted probabilities (e.g., softmax output)
    labels: numpy array of shape (n,), ground truth class indices
    num_classes: total number of classes
    """
    n = pred.shape[0]
    # Convert labels to one-hot encoding
    one_hot = cp.zeros_like(pred)
    one_hot[cp.arange(n), labels] = 1
    # Compute mean squared error
    return cp.mean((pred - one_hot) ** 2)


# 两层 GCN 模型训练
def train_gcn(
    A, X, Y, train_mask, test_mask, hidden_dim=4, num_classes=2, epochs=200, lr=1
):
    N, F = X.shape

    # 初始化权重
    limit1 = cp.sqrt(6.0 / (F + hidden_dim))

    W1 = cp.random.uniform(-limit1, limit1, size=(F, hidden_dim))
    limit2 = cp.sqrt(6.0 / (num_classes + hidden_dim))
    W2 = cp.random.uniform(-limit2, limit2, size=(hidden_dim, num_classes))

    A_hat = normalize_adj(A)

    for epoch in range(epochs):
        # ---- 前向传播 ----
        Z1 = A_hat @ X @ W1  # 第一层

        H1 = relu(Z1)  # 激活

        Z2 = A_hat @ H1 @ W2  # 第二层

        out = softmax(Z2)  # 输出概率

        # ---- 反向传播 ----
        Y_onehot = one_hot(Y, num_classes)
        dZ2 = cp.zeros_like(out)
        dZ2[train_mask] = (out[train_mask] - Y_onehot[train_mask]) / num_train
        # dZ2 = (out - Y_onehot) / N  # 损失对 Z2 的导数

        dW2 = H1.T @ A_hat.T @ dZ2  # 第二层权重梯度

        dH1 = dZ2 @ W2.T
        dZ1 = dH1 * relu_derivative(Z1)
        dW1 = X.T @ A_hat.T @ dZ1  # 第一层权重梯度

        # ---- 梯度下降 ----
        W1 -= lr * dW1
        W2 -= lr * dW2

        if epoch % 10 == 0:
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

    return W1, W2


def encode_label(labels):
    label_encoder = LabelEncoder()
    labels = label_encoder.fit_transform(labels)
    # labels = to_categorical(labels)
    return labels, label_encoder.classes_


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


X = cp.array(X, dtype=int)

N = X.shape[0]  # the number of nodes
F = X.shape[1]  # the size of node features

# parse the edge
edge_list = []
for edge in all_edges:
    e = edge.split("\t")
    edge_list.append((e[0], e[1]))


num_classes = len(set(labels))


# Shuffle the data because the raw data is ordered based on the label
random_state = 12
cp.random.seed(random_state)
# all_data = shuffle(all_data, random_state=random_state)


# build the graph
G = nx.Graph()
G.add_nodes_from(nodes)
G.add_edges_from(edge_list)

# obtain the adjacency matrix (A)
A = nx.adjacency_matrix(G)
A = cp.asarray(A.toarray(), dtype=cp.int64)

num_nodes = N
num_train = 140
num_val = 500
num_test = 1000

perm = cp.random.permutation(num_nodes)

train_mask = cp.zeros(num_nodes, dtype=bool)
val_mask = cp.zeros(num_nodes, dtype=bool)
test_mask = cp.zeros(num_nodes, dtype=bool)

# 分配索引
train_mask[perm[:num_train]] = True
val_mask[perm[num_train : num_train + num_val]] = True
test_mask[perm[num_train + num_val : num_train + num_val + num_test]] = True

labels_encoded, classes = encode_label(labels)
labels_encoded = cp.array(labels_encoded, dtype=int)

# print(labels_encoded)

W1, W2 = train_gcn(
    A,
    X,
    labels_encoded,
    train_mask,
    test_mask,
    hidden_dim=16,
    num_classes=7,
    epochs=300,
    lr=0.5,
)

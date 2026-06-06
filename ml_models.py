# utils/ml_models.py
import numpy as np
import pandas as pd
from collections import deque, Counter
import heapq
import itertools
import math
import random

# ==============================================================================
# PHASE 1 & 2: INTUITIVE GRAPH & CLASSICAL/BEYOND CLASSICAL SEARCH
# ==============================================================================

def build_graph(df):
    symptom_cols = [col for col in df.columns if col.startswith('Symptom')]
    graph = {} 
    for _, row in df.iterrows():
        symptoms = [row[col] for col in symptom_cols if pd.notna(row[col]) and str(row[col]).strip() != ''] 
        symptoms = [s.strip() for s in symptoms]
        for s in symptoms:
            if s not in graph:
                graph[s] = set()
            for other in symptoms:
                if other != s:
                    graph[s].add(other)                
    return {k: sorted(list(v)) for k, v in graph.items()}


class AIAgent:
    def __init__(self, symptom_graph):
        self.graph = symptom_graph

    def perceive(self, state):
        return self.graph.get(state, [])

    def act(self, action):
        return action

    def goal_test(self, current_state, target_goal):
        return current_state == target_goal

    def get_cost(self, state1, state2):
        return 1


# Uninformed Search Algorithms

def breadth_first_search(agent, start_node, goal_node):
    queue = deque([[start_node]])    
    visited = {start_node}
    nodes_explored = 0
    while queue:
        current_path = queue.popleft()   
        last_symptom = current_path[-1] 
        nodes_explored += 1
        if agent.goal_test(last_symptom, goal_node):
            return current_path, nodes_explored      
        for neighbor in agent.perceive(last_symptom):
            if neighbor not in visited:
                visited.add(neighbor)
                new_path = list(current_path)
                new_path.append(neighbor)
                queue.append(new_path)            
    return None, nodes_explored


def depth_first_search(agent, start_node, goal_node):
    stack = [[start_node]]
    visited = set()  
    nodes_explored = 0
    while stack:
        current_path = stack.pop()   
        last_symptom = current_path[-1]
        if last_symptom in visited:  
            continue
        visited.add(last_symptom)
        nodes_explored += 1
        if agent.goal_test(last_symptom, goal_node):
            return current_path, nodes_explored
        neighbors = agent.perceive(last_symptom) 
        # Stack behavior: process in original order or reverse. Let's match DFS dump
        for neighbor in neighbors:
            if neighbor not in visited:
                new_path = list(current_path) 
                new_path.append(neighbor)
                stack.append(new_path)
    return None, nodes_explored


def depth_limited_search(agent, start_node, goal_node, limit):
    stack = [([start_node], 0)]
    visited = {} 
    nodes_explored = 0
    while stack:
        path, depth = stack.pop()
        current_symptom = path[-1]
        nodes_explored += 1
        if agent.goal_test(current_symptom, goal_node): 
            return path, nodes_explored
        if depth < limit: 
            for neighbor in agent.perceive(current_symptom): 
                if neighbor not in visited or visited[neighbor] > depth + 1: 
                    visited[neighbor] = depth + 1
                    new_path = list(path)
                    new_path.append(neighbor)
                    stack.append((new_path, depth + 1))
    return None, nodes_explored


def iterative_deepening_search(agent, start_node, goal_node, max_depth=10):
    total_nodes_overall = 0
    for limit in range(max_depth + 1):
        path, nodes_in_this_run = depth_limited_search(agent, start_node, goal_node, limit)
        total_nodes_overall += nodes_in_this_run
        if path:
            return path, total_nodes_overall
    return None, total_nodes_overall


def uniform_cost_search(agent, start_node, goal_node, severity_map):
    counter = itertools.count()  
    pq = [(0, next(counter), [start_node])] 
    visited = {}
    nodes_explored = 0
    while pq:
        current_cost, _, path = heapq.heappop(pq)
        current_symptom = path[-1]
        if current_symptom in visited and visited[current_symptom] <= current_cost:
            continue
        visited[current_symptom] = current_cost
        nodes_explored += 1
        if agent.goal_test(current_symptom, goal_node):
            return path, current_cost, nodes_explored
        for neighbor in agent.perceive(current_symptom):
            weight = severity_map.get(neighbor, 1)
            new_cost = current_cost + weight
            if neighbor not in visited or new_cost < visited[neighbor]:
                heapq.heappush(pq, (new_cost, next(counter), path + [neighbor]))
    return None, 0, nodes_explored


# Informed Search Algorithms

def heuristic(current_node, goal_node, graph):
    if current_node == goal_node:
        return 0
    neighbors_current = set(graph.get(current_node, [])) 
    neighbors_goal = set(graph.get(goal_node, [])) 
    common = neighbors_current.intersection(neighbors_goal)     
    return max(0, 100 - len(common))


def best_first_search(agent, start_node, goal_node):
    bfs_counter = itertools.count()
    pq = [(heuristic(start_node, goal_node, agent.graph), next(bfs_counter), [start_node])]
    visited = set()
    nodes_explored = 0  
    while pq:
        h_val, _, path = heapq.heappop(pq)
        current_symptom = path[-1]
        if current_symptom in visited:
            continue
        visited.add(current_symptom)
        nodes_explored += 1
        if agent.goal_test(current_symptom, goal_node):
            return path, nodes_explored
        for neighbor in agent.perceive(current_symptom):
            if neighbor not in visited:
                h_score = heuristic(neighbor, goal_node, agent.graph)
                heapq.heappush(pq, (h_score, next(bfs_counter), path + [neighbor]))
    return None, nodes_explored


def a_star_search(agent, start_node, goal_node, severity_map):
    start_h = heuristic(start_node, goal_node, agent.graph)
    pq = [(start_h, 0, [start_node])]
    visited = {} 
    nodes_explored = 0 
    while pq:
        f_score, g_score, path = heapq.heappop(pq)
        current_symptom = path[-1]     
        if current_symptom in visited and visited[current_symptom] <= f_score:
            continue      
        visited[current_symptom] = f_score
        nodes_explored += 1   
        if agent.goal_test(current_symptom, goal_node):
            return path, g_score, nodes_explored  
        for neighbor in agent.perceive(current_symptom): 
            weight = severity_map.get(neighbor, 1)
            new_g = g_score + weight         
            h_score = heuristic(neighbor, goal_node, agent.graph)    
            new_f = new_g + h_score 
            if neighbor not in visited or new_f < visited[neighbor]:
                new_path = list(path)
                new_path.append(neighbor)
                heapq.heappush(pq, (new_f, new_g, new_path))
    return None, 0, nodes_explored


# Beyond Classical / Local Search

def hill_climbing(agent, severity_map, start_state=None):
    all_symptoms = list(agent.graph.keys())
    current_state = start_state if start_state else random.choice(all_symptoms)
    path = [current_state]
    while True:
        current_severity = severity_map.get(current_state, 0)
        neighbors = agent.perceive(current_state)
        if not neighbors:
            break
        best_neighbor = None 
        best_neighbor_severity = current_severity
        for neighbor in neighbors:
            n_severity = severity_map.get(neighbor, 0)
            if n_severity > best_neighbor_severity:
                best_neighbor_severity = n_severity
                best_neighbor = neighbor
        if best_neighbor is None: 
            break
        current_state = best_neighbor
        path.append(current_state)
    return current_state, severity_map.get(current_state, 0), path


def simulated_annealing(agent, severity_map, start_temp=100, cooling_rate=0.95, start_state=None):
    all_symptoms = list(agent.graph.keys())
    current_state = start_state if start_state else random.choice(all_symptoms)
    current_severity = severity_map.get(current_state, 0)
    temp = start_temp
    path = [current_state]
    temp_history = []
    severity_history = [current_severity]
    while temp > 0.01: 
        temp_history.append(temp)
        neighbors = agent.perceive(current_state)
        if not neighbors:
            break
        next_state = random.choice(neighbors)  
        next_severity = severity_map.get(next_state, 0)
        delta = next_severity - current_severity 
        if delta > 0: 
            current_state = next_state
            current_severity = next_severity
            path.append(current_state)
        else:
            probability = math.exp(delta / temp)
            if random.random() < probability:
                current_state = next_state
                current_severity = next_severity
                path.append(current_state)
        severity_history.append(current_severity)
        temp *= cooling_rate  
    return current_state, current_severity, path, temp_history, severity_history


def local_beam_search(agent, severity_map, k):
    all_symptoms = list(agent.graph.keys())
    current_states = random.sample(all_symptoms, k)  
    steps = 0
    history = [list(current_states)]
    while True:
        all_neighbors = []
        for state in current_states: 
            neighbors = agent.perceive(state)
            for n in neighbors:
                all_neighbors.append((severity_map.get(n, 0), n))  
        if not all_neighbors:
            break
        all_neighbors.sort(key=lambda x: x[0], reverse=True)  
        top_k_neighbors = []
        seen = set()
        for sev, name in all_neighbors:
            if name not in seen:
                seen.add(name)
                top_k_neighbors.append((sev, name))
            if len(top_k_neighbors) == k:
                break
        if not top_k_neighbors:
            break
        current_best_severity = max([severity_map.get(s, 0) for s in current_states]) 
        new_best_severity = top_k_neighbors[0][0]
        if new_best_severity <= current_best_severity:
            break 
        current_states = [item[1] for item in top_k_neighbors] 
        history.append(list(current_states))
        steps += 1
    best_final_state = current_states[0]
    return best_final_state, severity_map.get(best_final_state, 0), steps, history


# Adversarial Search

def minimax(state, depth, is_max_player, agent, severity_map, count_dict):
    count_dict['minimax_nodes'] += 1 
    if depth == 0:
        return severity_map.get(state, 1)
    neighbors = agent.perceive(state)
    if not neighbors:
        return severity_map.get(state, 1)
    if is_max_player:
        best_val = -math.inf
        for neighbor in neighbors:
            value = minimax(neighbor, depth - 1, False, agent, severity_map, count_dict)
            best_val = max(best_val, value)
        return best_val
    else:
        best_val = math.inf
        for neighbor in neighbors:
            value = minimax(neighbor, depth - 1, True, agent, severity_map, count_dict)
            best_val = min(best_val, value)
        return best_val


def alpha_beta(state, depth, alpha, beta, is_max_player, agent, severity_map, count_dict):
    count_dict['ab_nodes'] += 1
    if depth == 0:
        return severity_map.get(state, 1)
    neighbors = agent.perceive(state)
    if not neighbors:
        return severity_map.get(state, 1)
    if is_max_player:
        best_val = -math.inf
        for neighbor in neighbors:
            value = alpha_beta(neighbor, depth - 1, alpha, beta, False, agent, severity_map, count_dict)
            best_val = max(best_val, value)
            alpha = max(alpha, best_val)
            if beta <= alpha:
                break 
        return best_val
    else:
        best_val = math.inf
        for neighbor in neighbors:
            value = alpha_beta(neighbor, depth - 1, alpha, beta, True, agent, severity_map, count_dict)
            best_val = min(best_val, value)
            beta = min(beta, best_val)
            if beta <= alpha:
                break 
        return best_val


# ==============================================================================
# PHASE 3: CONSTRAINT SATISFACTION PROBLEM (CSP)
# ==============================================================================

# Unary & Pair Consistency checks

def constraint_no_duplicate(sym_i, sym_j):
    return sym_i != sym_j

def constraint_has_severity(sym, severity_dict):
    return sym in severity_dict

def constraint_belongs_to_disease(sym, disease_symptoms_dict, target_disease):
    return sym in disease_symptoms_dict.get(target_disease, set())

def constraint_min_severity(assignment, severity_dict):
    return any(severity_dict.get(s, 0) >= 3 for s in assignment.values())

def constraint_ordering(sym_1, sym_2, severity_dict):
    return severity_dict.get(sym_1, 0) <= severity_dict.get(sym_2, 0)


def is_consistent_pair(var_i, val_i, var_j, val_j, severity_dict):
    if not constraint_no_duplicate(val_i, val_j):
        return False
    if var_i == 'Symptom_1' and var_j == 'Symptom_2':
        if not constraint_ordering(val_i, val_j, severity_dict):
            return False
    if var_i == 'Symptom_2' and var_j == 'Symptom_1':
        if not constraint_ordering(val_j, val_i, severity_dict):
            return False
    return True


def is_valid_value(sym, severity_dict, disease_symptoms_dict, target_disease):
    return constraint_has_severity(sym, severity_dict) and constraint_belongs_to_disease(sym, disease_symptoms_dict, target_disease)


def check_assignment(assignment, variables, severity_dict):
    vars_assigned = list(assignment.keys())
    for i in range(len(vars_assigned)):
        for j in range(i + 1, len(vars_assigned)):
            vi, vj = vars_assigned[i], vars_assigned[j]
            if not is_consistent_pair(vi, assignment[vi], vj, assignment[vj], severity_dict):
                return False
    if len(assignment) == len(variables):
        if not constraint_min_severity(assignment, severity_dict):
            return False
    return True


# AC-3 Algorithm

def revise(domains, var_i, var_j, severity_dict):
    revised = False
    values_to_remove = []
    for val_i in domains[var_i]:
        has_support = False
        for val_j in domains[var_j]:
            if is_consistent_pair(var_i, val_i, var_j, val_j, severity_dict):
                has_support = True
                break
        if not has_support:
            values_to_remove.append(val_i)
            revised = True
    for val in values_to_remove:
        domains[var_i].remove(val)
    return revised


def ac3(domains, variables, severity_dict):
    queue = deque()
    for i in range(len(variables)):
        for j in range(len(variables)):
            if i != j:
                queue.append((variables[i], variables[j]))
    while queue:
        var_i, var_j = queue.popleft()
        if revise(domains, var_i, var_j, severity_dict):
            if len(domains[var_i]) == 0:
                return False
            for var_k in variables:
                if var_k != var_i and var_k != var_j:
                    queue.append((var_k, var_i))
    return True


# Backtracking Solvers

def basic_backtracking(assignment, domains, variables, severity_dict, stats_dict=None):
    if stats_dict is not None:
        stats_dict['backtracks'] += 1
    if len(assignment) == len(variables):
        return assignment
    unassigned = [v for v in variables if v not in assignment]
    var = unassigned[0]
    for value in domains[var]:
        assignment[var] = value
        if check_assignment(assignment, variables, severity_dict):
            result = basic_backtracking(assignment, domains, variables, severity_dict, stats_dict)
            if result is not None:
                return result
        del assignment[var]
    return None


def forward_check(assignment, domains, var, value, variables, severity_dict):
    removed = {}
    for other_var in variables:
        if other_var in assignment or other_var == var:
            continue
        removed[other_var] = []
        for val in list(domains[other_var]):
            if not is_consistent_pair(var, value, other_var, val, severity_dict):
                domains[other_var].remove(val)
                removed[other_var].append(val)
        if len(domains[other_var]) == 0:
            return None
    return removed


def backtracking_with_fc(assignment, domains, variables, severity_dict, stats_dict=None):
    if stats_dict is not None:
        stats_dict['backtracks'] += 1
    if len(assignment) == len(variables):
        return assignment
    unassigned = [v for v in variables if v not in assignment]
    var = unassigned[0]
    for value in domains[var]:
        assignment[var] = value
        if check_assignment(assignment, variables, severity_dict):
            removed = forward_check(assignment, domains, var, value, variables, severity_dict)
            if removed is not None:
                result = backtracking_with_fc(assignment, domains, variables, severity_dict, stats_dict)
                if result is not None:
                    return result
            if removed:
                for other_var, vals in removed.items():
                    domains[other_var].extend(vals)
        del assignment[var]
    return None


def select_mrv_variable(assignment, domains, variables):
    unassigned = [v for v in variables if v not in assignment]
    return min(unassigned, key=lambda v: len(domains[v]))


def backtracking_with_mrv(assignment, domains, variables, severity_dict, stats_dict=None):
    if stats_dict is not None:
        stats_dict['backtracks'] += 1
    if len(assignment) == len(variables):
        return assignment
    var = select_mrv_variable(assignment, domains, variables)
    for value in domains[var]:
        assignment[var] = value
        if check_assignment(assignment, variables, severity_dict):
            removed = forward_check(assignment, domains, var, value, variables, severity_dict)
            if removed is not None:
                result = backtracking_with_mrv(assignment, domains, variables, severity_dict, stats_dict)
                if result is not None:
                    return result
            if removed:
                for other_var, vals in removed.items():
                    domains[other_var].extend(vals)
        del assignment[var]
    return None


# Min-Conflicts Local Search

def count_violations(assignment, variables, severity_dict, disease_symptoms_dict, target_disease):
    violations = 0
    vars_list = list(assignment.keys())
    # 1. Binary checks
    for i in range(len(vars_list)):
        for j in range(i + 1, len(vars_list)):
            vi, vj = vars_list[i], vars_list[j]
            if not is_consistent_pair(vi, assignment[vi], vj, assignment[vj], severity_dict):
                violations += 1
    # 2. Severity check
    for sym in assignment.values():
        if not constraint_has_severity(sym, severity_dict):
            violations += 1
    # 3. Disease check
    for sym in assignment.values():
        if not constraint_belongs_to_disease(sym, disease_symptoms_dict, target_disease):
            violations += 1
    # 4. Min severity check
    if not constraint_min_severity(assignment, severity_dict):
        violations += 1
    return violations


def violations_for_var(var, value, assignment, variables, severity_dict, disease_symptoms_dict, target_disease):
    temp = dict(assignment)
    temp[var] = value
    return count_violations(temp, variables, severity_dict, disease_symptoms_dict, target_disease)


def min_conflicts(variables, domains, severity_dict, disease_symptoms_dict, target_disease, max_iterations=100):
    assignment = {}
    for var in variables:
        assignment[var] = random.choice(domains[var])
    violation_history = []
    for iteration in range(max_iterations):
        num_violations = count_violations(assignment, variables, severity_dict, disease_symptoms_dict, target_disease)
        violation_history.append(num_violations)
        if num_violations == 0:
            return assignment, violation_history
        conflicted_vars = []
        for var in variables:
            temp = dict(assignment)
            current_v = count_violations(temp, variables, severity_dict, disease_symptoms_dict, target_disease)
            for val in domains[var]:
                temp[var] = val
                if count_violations(temp, variables, severity_dict, disease_symptoms_dict, target_disease) < current_v:
                    conflicted_vars.append(var)
                    break
        if not conflicted_vars:
            conflicted_vars = list(variables)
        var = random.choice(conflicted_vars)
        best_value = min(domains[var], key=lambda val: violations_for_var(var, val, assignment, variables, severity_dict, disease_symptoms_dict, target_disease))
        assignment[var] = best_value
    final_violations = count_violations(assignment, variables, severity_dict, disease_symptoms_dict, target_disease)
    violation_history.append(final_violations)
    return assignment, violation_history


# ==============================================================================
# PHASE 4 & 5: MACHINE LEARNING MODELS FROM SCRATCH
# ==============================================================================

# 1. K-Means
def initialise_centroids(X, k, seed=42):
    np.random.seed(seed)
    indices = np.random.choice(X.shape[0], size=k, replace=False)
    return X[indices].copy()

def assign_clusters(X, centroids):
    distances = np.linalg.norm(X[:, np.newaxis] - centroids, axis=2)
    return np.argmin(distances, axis=1)

def update_centroids(X, labels, k, old_centroids):
    new_centroids = np.zeros((k, X.shape[1]))
    for i in range(k):
        pts = X[labels == i]
        new_centroids[i] = pts.mean(axis=0) if len(pts) > 0 else old_centroids[i]
    return new_centroids

def kmeans(X, k, max_iters=100, seed=42):
    centroids = initialise_centroids(X, k, seed)
    for iteration in range(max_iters):
        labels      = assign_clusters(X, centroids)
        new_cents   = update_centroids(X, labels, k, centroids)
        if np.allclose(centroids, new_cents):
            break
        centroids = new_cents
    dist_matrix       = np.linalg.norm(X[:, np.newaxis] - centroids, axis=2)
    assigned_dist     = dist_matrix[np.arange(len(X)), labels]
    inertia           = np.sum(assigned_dist ** 2)
    return labels, centroids, inertia, iteration + 1


# 2. K-Medoids
def compute_distance_matrix(X):
    # Optimised distance matrix calculation to prevent OOM
    # L2 distance
    return np.sqrt(np.sum((X[:, np.newaxis, :] - X[np.newaxis, :, :]) ** 2, axis=2))

def kmedoids(X, k, max_iters=50, seed=42):
    np.random.seed(seed)
    n = X.shape[0]
    D = compute_distance_matrix(X)
    medoid_idx = np.random.choice(n, k, replace=False)

    def assign_and_cost(meds):
        dist_to_meds = D[:, meds]            
        lbls  = np.argmin(dist_to_meds, axis=1)
        cost  = np.sum(np.min(dist_to_meds, axis=1))
        return lbls, cost

    labels, total_cost = assign_and_cost(medoid_idx)

    for _ in range(max_iters):
        improved = False
        for m in range(k):
            for o in range(n):
                if o in medoid_idx:
                    continue
                candidate = medoid_idx.copy()
                candidate[m] = o
                _, new_cost = assign_and_cost(candidate)
                if new_cost < total_cost:
                    total_cost = new_cost
                    medoid_idx = candidate
                    improved   = True
        if not improved:
            break

    labels, total_cost = assign_and_cost(medoid_idx)
    return labels, medoid_idx, total_cost


def cluster_purity(true_labels, cluster_labels):
    total = len(true_labels)
    purity = 0
    for cid in np.unique(cluster_labels):
        mask   = cluster_labels == cid
        counts = Counter(true_labels[mask])
        if counts:
            purity += counts.most_common(1)[0][1]
    return purity / total


# 3. Binary Perceptron
class Perceptron:
    def __init__(self, learning_rate=0.01, n_epochs=50):
        self.learning_rate = learning_rate
        self.n_epochs      = n_epochs
        self.weights       = None
        self.bias          = None
        self.training_accuracies = []

    def _step(self, x):
        return (x > 0).astype(int)

    def fit(self, X, y, callback=None):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias    = 0.0
        self.training_accuracies = []

        for epoch in range(self.n_epochs):
            for i, x_i in enumerate(X):
                z       = np.dot(x_i, self.weights) + self.bias
                y_hat   = 1 if z > 0 else 0
                error   = y[i] - y_hat
                self.weights += self.learning_rate * error * x_i
                self.bias    += self.learning_rate * error
            preds    = self._step(X @ self.weights + self.bias)
            acc      = np.mean(preds == y)
            self.training_accuracies.append(acc)
            if callback:
                callback(epoch, acc)

    def predict(self, X):
        return self._step(X @ self.weights + self.bias)


# 4. Widrow-Hoff Delta Rule
class DeltaRule:
    def __init__(self, learning_rate=0.01, n_epochs=100):
        self.lr       = learning_rate
        self.n_epochs = n_epochs
        self.weights  = None
        self.bias     = None
        self.mse_history = []

    def fit(self, X, y, callback=None):
        n_samples, n_features = X.shape
        self.weights = np.random.randn(n_features) * 0.01
        self.bias    = np.random.randn() * 0.01
        self.mse_history = []

        for epoch in range(self.n_epochs):
            output = X @ self.weights + self.bias      
            error  = y - output                         
            dW = (error @ X) / n_samples
            db = error.mean()
            self.weights += self.lr * dW
            self.bias    += self.lr * db
            mse = np.mean(error ** 2)
            self.mse_history.append(mse)
            if callback:
                callback(epoch, mse)

    def predict(self, X):
        return X @ self.weights + self.bias


# 5. Multi-Layer Perceptron (MLP) from Scratch

def relu(x):
    return np.maximum(0, x)

def relu_derivative(x):
    return (x > 0).astype(float)

def softmax(x):
    # Stable softmax
    e = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

def to_one_hot(y, num_classes):
    oh = np.zeros((len(y), num_classes))
    oh[np.arange(len(y)), y] = 1
    return oh

def cross_entropy_loss(y_true_oh, y_pred):
    y_pred = np.clip(y_pred, 1e-12, 1 - 1e-12)
    return -np.sum(y_true_oh * np.log(y_pred)) / y_true_oh.shape[0]

def accuracy(y_true, y_pred_proba):
    return np.mean(np.argmax(y_pred_proba, axis=1) == y_true)


class MLP:
    def __init__(self, input_size, hidden_sizes, output_size, seed=42):
        np.random.seed(seed)
        self.output_size = output_size
        layer_sizes = [input_size] + hidden_sizes + [output_size]
        L = len(layer_sizes) - 1

        self.W = [
            np.random.randn(layer_sizes[i], layer_sizes[i+1])
            * np.sqrt(2.0 / layer_sizes[i])
            for i in range(L)
        ]
        self.b = [np.zeros((1, layer_sizes[i+1])) for i in range(L)]

        # Adam optimiser variables
        self.mW = [np.zeros_like(w) for w in self.W]
        self.vW = [np.zeros_like(w) for w in self.W]
        self.mb = [np.zeros_like(bi) for bi in self.b]
        self.vb = [np.zeros_like(bi) for bi in self.b]
        self.adam_t = 0

        self.loss_history       = []
        self.train_acc_history  = []
        self.test_acc_history   = []

    def forward(self, X, training=False, dropout_rate=0.3):
        self._cache = {'A0': X}
        A = X
        L = len(self.W)

        for i in range(L - 1):                     
            Z = A @ self.W[i] + self.b[i]
            A = relu(Z)
            if training and dropout_rate > 0:
                mask = (np.random.rand(*A.shape) > dropout_rate) / (1 - dropout_rate)
                A   *= mask
                self._cache[f'mask{i+1}'] = mask
            self._cache[f'Z{i+1}'] = Z
            self._cache[f'A{i+1}'] = A

        Z_out = A @ self.W[-1] + self.b[-1]
        A_out = softmax(Z_out)
        self._cache[f'Z{L}'] = Z_out
        self._cache[f'A{L}'] = A_out
        return A_out

    def backward(self, y_oh, dropout_rate=0.3):
        n = y_oh.shape[0]
        L = len(self.W)
        gW = [None] * L
        gb = [None] * L

        dA = self._cache[f'A{L}'] - y_oh

        for i in reversed(range(L)):
            A_prev = self._cache[f'A{i}']
            gW[i]  = A_prev.T @ dA / n
            gb[i]  = dA.sum(axis=0, keepdims=True) / n
            if i > 0:
                dA = dA @ self.W[i].T * relu_derivative(self._cache[f'Z{i}'])
                if f'mask{i}' in self._cache:
                    dA *= self._cache[f'mask{i}']
        return gW, gb

    def _adam_update(self, gW, gb, lr, beta1=0.9, beta2=0.999, eps=1e-8):
        self.adam_t += 1
        bc1 = 1 - beta1 ** self.adam_t
        bc2 = 1 - beta2 ** self.adam_t
        for i in range(len(self.W)):
            self.mW[i] = beta1 * self.mW[i] + (1 - beta1) * gW[i]
            self.vW[i] = beta2 * self.vW[i] + (1 - beta2) * gW[i] ** 2
            self.mb[i] = beta1 * self.mb[i] + (1 - beta1) * gb[i]
            self.vb[i] = beta2 * self.vb[i] + (1 - beta2) * gb[i] ** 2
            self.W[i] -= lr * (self.mW[i] / bc1) / (np.sqrt(self.vW[i] / bc2) + eps)
            self.b[i] -= lr * (self.mb[i] / bc1) / (np.sqrt(self.vb[i] / bc2) + eps)

    def fit(self, X_tr, y_tr, X_val, y_val,
            lr=0.001, n_epochs=100, batch_size=64,
            dropout_rate=0.3, lr_decay=0.90, decay_every=100,
            epoch_callback=None):

        current_lr = lr
        n          = X_tr.shape[0]
        y_oh       = to_one_hot(y_tr, self.output_size)
        
        self.loss_history = []
        self.train_acc_history = []
        self.test_acc_history = []
        self.adam_t = 0

        for epoch in range(1, n_epochs + 1):
            if epoch > 1 and (epoch - 1) % decay_every == 0:
                current_lr *= lr_decay

            perm = np.random.permutation(n)
            Xs, Ys = X_tr[perm], y_oh[perm]

            for start in range(0, n, batch_size):
                Xb = Xs[start : start + batch_size]
                yb = Ys[start : start + batch_size]
                self.forward(Xb, training=True, dropout_rate=dropout_rate)
                gW, gb = self.backward(yb, dropout_rate)
                self._adam_update(gW, gb, current_lr)

            # Evaluate
            p_tr  = self.forward(X_tr,  training=False)
            p_val = self.forward(X_val, training=False)
            loss  = cross_entropy_loss(y_oh, p_tr)
            tr_a  = accuracy(y_tr,  p_tr)
            va_a  = accuracy(y_val, p_val)
            
            self.loss_history.append((epoch, loss))
            self.train_acc_history.append((epoch, tr_a))
            self.test_acc_history.append((epoch, va_a))
            
            if epoch_callback:
                epoch_callback(epoch, loss, tr_a, va_a)

    def predict(self, X):
        return np.argmax(self.forward(X, training=False), axis=1)

"""
Stochastic Traveling Salesman Problem (TSP) using PuLP
Two-Stage Stochastic Programming with Scenario-Based Uncertain Distances

First Stage: Decide tour sequence (same for all scenarios)
Second Stage: Realize actual distances based on scenario (traffic conditions)
Objective: Minimize expected total travel distance
"""

import pulp
import math
import random

# Set seed for reproducibility
random.seed(42)

# Create a small instance with 5 cities
# City coordinates (x, y)
cities = {
    0: (0, 0),
    1: (3, 4),
    2: (6, 1),
    3: (2, 5),
    4: (5, 3)
}

n = len(cities)

# Calculate base Euclidean distances
def base_distance(city1, city2):
    x1, y1 = cities[city1]
    x2, y2 = cities[city2]
    return math.sqrt((x2 - x1)**2 + (y2 - y1)**2)

base_distances = {(i, j): base_distance(i, j) for i in cities for j in cities if i != j}

# Define scenarios representing different traffic conditions
# Each scenario has congestion around specific nodes
scenarios = {
    'congestion_at_2': {
        'probability': 0.35,
        'congested_nodes': [2],  # Heavy traffic around city 2
        'multiplier': 2.5,  # 2.5x slower for routes involving city 2
        'description': 'Congestion at city 2'
    },
    'normal_traffic': {
        'probability': 0.30,
        'congested_nodes': [],  # No congestion
        'multiplier': 1.0,  # Normal
        'description': 'Normal traffic'
    },
    'congestion_at_4': {
        'probability': 0.35,
        'congested_nodes': [4],  # Heavy traffic around city 4
        'multiplier': 2.5,  # 2.5x slower for routes involving city 4
        'description': 'Congestion at city 4'
    }
}

# Calculate scenario-specific distances
scenario_distances = {}
for s in scenarios:
    scenario_distances[s] = {}
    congested = scenarios[s]['congested_nodes']
    mult = scenarios[s]['multiplier']

    for (i, j) in base_distances:
        # Apply multiplier if either endpoint is in congested nodes
        if i in congested or j in congested:
            scenario_distances[s][i, j] = base_distances[i, j] * mult
        else:
            scenario_distances[s][i, j] = base_distances[i, j]

print("="*60)
print("STOCHASTIC TSP - Two-Stage Formulation")
print("="*60)
print(f"\nNumber of cities: {n}")
print(f"Number of scenarios: {len(scenarios)}\n")

for s, data in scenarios.items():
    if data['congested_nodes']:
        print(f"  Scenario '{s}': prob={data['probability']:.2f}, "
              f"congested nodes={data['congested_nodes']}, "
              f"multiplier={data['multiplier']:.1f}x ({data['description']})")
    else:
        print(f"  Scenario '{s}': prob={data['probability']:.2f}, "
              f"no congestion ({data['description']})")

# Create the two-stage stochastic model
model = pulp.LpProblem("Stochastic_TSP", pulp.LpMinimize)

# FIRST-STAGE DECISION VARIABLES
# x[i,j] = 1 if we travel from city i to city j (same for all scenarios)
x = pulp.LpVariable.dicts("x", base_distances.keys(), cat='Binary')

# u[i] = position of city i in tour (MTZ subtour elimination)
u = pulp.LpVariable.dicts("u", range(n), lowBound=0, upBound=n-1, cat='Integer')

# OBJECTIVE: Minimize expected total distance
# E[total_distance] = sum over scenarios of (probability * distance * x[i,j])
# This directly computes expected distance across all scenarios
expected_distances = {
    (i, j): sum(scenarios[s]['probability'] * scenario_distances[s][i, j]
                for s in scenarios)
    for (i, j) in base_distances
}

model += pulp.lpSum([expected_distances[i, j] * x[i, j]
                      for (i, j) in base_distances]), "expected_total_distance"

# FIRST-STAGE CONSTRAINTS
# 1. Each city must be left exactly once
for i in cities:
    model += pulp.lpSum([x[i, j] for j in cities if i != j]) == 1, f"leave_city_{i}"

# 2. Each city must be entered exactly once
for j in cities:
    model += pulp.lpSum([x[i, j] for i in cities if i != j]) == 1, f"enter_city_{j}"

# 3. MTZ subtour elimination constraints
model += u[0] == 0, "start_city"

for i in cities:
    for j in cities:
        if i != j and i != 0 and j != 0:
            model += u[j] >= u[i] + 1 - n * (1 - x[i, j]), f"subtour_{i}_{j}"

# Solve the model
print("\n" + "="*60)
print("Solving Two-Stage Stochastic TSP...")
print("="*60)

model.solve(pulp.PULP_CBC_CMD(msg=0))

# Display results
print(f"\nStatus: {pulp.LpStatus[model.status]}")
print(f"Expected Tour Length: {pulp.value(model.objective):.2f}")

# Extract the optimal tour (first-stage decision)
tour = []
current = 0
tour.append(current)

while len(tour) < n:
    for j in cities:
        if current != j and pulp.value(x[current, j]) == 1:
            tour.append(j)
            current = j
            break

print("\n" + "="*60)
print("OPTIMAL TOUR (First-Stage Decision)")
print("="*60)
print(" -> ".join(map(str, tour)) + " -> 0")

# Show tour details for each scenario
print("\n" + "="*60)
print("SCENARIO ANALYSIS (Second-Stage Realizations)")
print("="*60)

for s in scenarios:
    print(f"\n{scenarios[s]['description'].upper()} (Scenario '{s}'):")
    print(f"  Probability: {scenarios[s]['probability']:.1%}")
    print(f"  Distance multiplier: {scenarios[s]['multiplier']:.1f}x")

    total_dist = 0
    for i in range(len(tour)):
        from_city = tour[i]
        to_city = tour[(i + 1) % len(tour)] if i < len(tour) - 1 else 0
        dist = scenario_distances[s][from_city, to_city]
        total_dist += dist
        print(f"    City {from_city} -> City {to_city}: {dist:.2f}")

    print(f"  Total distance in scenario: {total_dist:.2f}")
    print(f"  Weighted contribution to objective: {scenarios[s]['probability'] * total_dist:.2f}")

# Calculate deterministic solution for comparison
print("\n" + "="*60)
print("COMPARISON WITH DETERMINISTIC SOLUTION")
print("="*60)

# Expected distance (using base distances)
expected_base_dist = sum(base_distances[tour[i], tour[(i+1) % len(tour)] if i < len(tour)-1 else 0]
                         for i in range(len(tour)))

print(f"\nDeterministic tour length (base distances): {expected_base_dist:.2f}")

# Calculate expected value
expected_value = sum(
    scenarios[s]['probability'] * sum(
        scenario_distances[s][tour[i], tour[(i+1) % len(tour)] if i < len(tour)-1 else 0]
        for i in range(len(tour))
    )
    for s in scenarios
)

print(f"Expected tour length (stochastic): {expected_value:.2f}")
print(f"Value of Stochastic Solution (VSS): {abs(expected_base_dist - expected_value):.2f}")

print("\n" + "="*60)
print("WAIT-AND-SEE ANALYSIS")
print("Solving each scenario independently (if we knew the future)")
print("="*60)

# Solve each scenario independently to see what tour would be optimal
wait_and_see_tours = {}
wait_and_see_costs = {}

for s in scenarios:
    # Create a new model for this scenario
    scenario_model = pulp.LpProblem(f"TSP_Scenario_{s}", pulp.LpMinimize)

    # Decision variables for this scenario
    x_s = pulp.LpVariable.dicts(f"x_{s}", base_distances.keys(), cat='Binary')
    u_s = pulp.LpVariable.dicts(f"u_{s}", range(n), lowBound=0, upBound=n-1, cat='Integer')

    # Objective: minimize distance for THIS scenario only
    scenario_model += pulp.lpSum([scenario_distances[s][i, j] * x_s[i, j]
                                   for (i, j) in base_distances])

    # Same constraints as before
    for i in cities:
        scenario_model += pulp.lpSum([x_s[i, j] for j in cities if i != j]) == 1
    for j in cities:
        scenario_model += pulp.lpSum([x_s[i, j] for i in cities if i != j]) == 1

    scenario_model += u_s[0] == 0
    for i in cities:
        for j in cities:
            if i != j and i != 0 and j != 0:
                scenario_model += u_s[j] >= u_s[i] + 1 - n * (1 - x_s[i, j])

    # Solve
    scenario_model.solve(pulp.PULP_CBC_CMD(msg=0))

    # Extract tour
    scenario_tour = []
    current = 0
    scenario_tour.append(current)
    while len(scenario_tour) < n:
        for j in cities:
            if current != j and pulp.value(x_s[current, j]) == 1:
                scenario_tour.append(j)
                current = j
                break

    wait_and_see_tours[s] = scenario_tour
    wait_and_see_costs[s] = pulp.value(scenario_model.objective)

    print(f"\n{scenarios[s]['description']}:")
    print(f"  Optimal tour if we knew this scenario: {' -> '.join(map(str, scenario_tour))} -> 0")
    print(f"  Cost in this scenario: {wait_and_see_costs[s]:.2f}")

# Calculate Wait-and-See expected value
ws_expected = sum(scenarios[s]['probability'] * wait_and_see_costs[s] for s in scenarios)
print(f"\nWait-and-See Expected Value: {ws_expected:.2f}")
print(f"Here-and-Now Expected Value: {expected_value:.2f}")
print(f"Expected Value of Perfect Information (EVPI): {expected_value - ws_expected:.2f}")

print("\n" + "="*60)
print("SUMMARY")
print("="*60)
print(f"Different scenarios prefer different tours!")
print(f"The stochastic solution chooses a tour that hedges between scenarios.")
print(f"\nStochastic solution tour: {' -> '.join(map(str, tour))} -> 0")
print(f"Expected cost: {expected_value:.2f}")
print(f"\nIf we had perfect information, we could save: {expected_value - ws_expected:.2f}")
print(f"But since we don't know the future, the stochastic solution is optimal.")

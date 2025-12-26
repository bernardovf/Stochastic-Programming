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
# Each scenario has different distance multipliers
scenarios = {
    'good_traffic': {
        'probability': 0.3,
        'multiplier': 0.8,  # 20% faster
        'description': 'Light traffic'
    },
    'normal_traffic': {
        'probability': 0.5,
        'multiplier': 1.0,  # Normal
        'description': 'Normal traffic'
    },
    'heavy_traffic': {
        'probability': 0.2,
        'multiplier': 1.5,  # 50% slower
        'description': 'Heavy traffic'
    }
}

# Calculate scenario-specific distances
scenario_distances = {}
for s in scenarios:
    mult = scenarios[s]['multiplier']
    scenario_distances[s] = {(i, j): base_distances[i, j] * mult for (i, j) in base_distances}

print("="*60)
print("STOCHASTIC TSP - Two-Stage Formulation")
print("="*60)
print(f"\nNumber of cities: {n}")
print(f"Number of scenarios: {len(scenarios)}\n")

for s, data in scenarios.items():
    print(f"  Scenario '{s}': prob={data['probability']:.1f}, "
          f"multiplier={data['multiplier']:.1f}x ({data['description']})")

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
print("SUMMARY")
print("="*60)
print(f"The optimal tour remains the same across all scenarios,")
print(f"but the actual travel time/distance varies:")
print(f"  Best case (light traffic):  {sum(scenario_distances['good_traffic'][tour[i], tour[(i+1) % len(tour)] if i < len(tour)-1 else 0] for i in range(len(tour))):.2f}")
print(f"  Expected case:              {expected_value:.2f}")
print(f"  Worst case (heavy traffic): {sum(scenario_distances['heavy_traffic'][tour[i], tour[(i+1) % len(tour)] if i < len(tour)-1 else 0] for i in range(len(tour))):.2f}")

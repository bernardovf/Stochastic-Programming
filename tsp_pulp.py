"""
Simple Traveling Salesman Problem (TSP) using PuLP
Uses Miller-Tucker-Zemlin (MTZ) formulation for subtour elimination
"""

import pulp
import math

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

# Calculate Euclidean distances
def distance(city1, city2):
    x1, y1 = cities[city1]
    x2, y2 = cities[city2]
    return math.sqrt((x2 - x1)**2 + (y2 - y1)**2)

# Create distance matrix
distances = {(i, j): distance(i, j) for i in cities for j in cities if i != j}

# Create the model
model = pulp.LpProblem("TSP", pulp.LpMinimize)

# Decision variables
# x[i,j] = 1 if we travel from city i to city j, 0 otherwise
x = pulp.LpVariable.dicts("x", distances.keys(), cat='Binary')

# u[i] = position of city i in the tour (for subtour elimination)
# u[0] = 0 (start at city 0), u[i] in [1, n-1] for other cities
u = pulp.LpVariable.dicts("u", range(n), lowBound=0, upBound=n-1, cat='Integer')

# Objective: minimize total distance
model += pulp.lpSum([distances[i, j] * x[i, j] for (i, j) in distances])

# Constraints
# 1. Each city must be left exactly once
for i in cities:
    model += pulp.lpSum([x[i, j] for j in cities if i != j]) == 1, f"leave_city_{i}"

# 2. Each city must be entered exactly once
for j in cities:
    model += pulp.lpSum([x[i, j] for i in cities if i != j]) == 1, f"enter_city_{j}"

# 3. MTZ subtour elimination constraints
# Fix starting city
model += u[0] == 0, "start_city"

# Subtour elimination: if we go from i to j, then u[j] >= u[i] + 1
for i in cities:
    for j in cities:
        if i != j and i != 0 and j != 0:
            model += u[j] >= u[i] + 1 - n * (1 - x[i, j]), f"subtour_{i}_{j}"

# Solve the model
print("Solving TSP with {} cities...".format(n))
model.solve(pulp.PULP_CBC_CMD(msg=1))

# Display results
print("\n" + "="*50)
print(f"Status: {pulp.LpStatus[model.status]}")
print(f"Optimal Tour Length: {pulp.value(model.objective):.2f}")
print("="*50)

# Extract the tour
tour = []
current = 0
tour.append(current)

while len(tour) < n:
    for j in cities:
        if current != j and pulp.value(x[current, j]) == 1:
            tour.append(j)
            current = j
            break

print("\nOptimal Tour:")
print(" -> ".join(map(str, tour)) + " -> 0")

print("\nTour Details:")
total_dist = 0
for i in range(len(tour)):
    from_city = tour[i]
    to_city = tour[(i + 1) % len(tour)] if i < len(tour) - 1 else 0
    dist = distances[from_city, to_city]
    total_dist += dist
    print(f"  City {from_city} {cities[from_city]} -> City {to_city} {cities[to_city]}: {dist:.2f}")

print(f"\nTotal distance: {total_dist:.2f}")

"""
Closed Itemset Mining
Implement the CHARM algorithm for frequent closed itemset mining.
python charm.py mushroom.txt 5000
python charm.py mushroom.txt 3000
"""
import sys
from collections import defaultdict


def load_data(filename):
    """Reads transactions from the file and returns a list of sets."""
    transactions = []
    try:
        with open(filename, 'r') as f:
            for line in f:
                if line.strip():
                    transactions.append(set(line.split()))
    except FileNotFoundError:
        print(f"Error: File {filename} not found.")
        sys.exit(1)
    return transactions


def get_initial_tidsets(transactions, minsup):
    """Converts horizontal data to vertical TID-sets for frequent items."""
    tidsets = defaultdict(set)
    for tid, transaction in enumerate(transactions):
        for item in transaction:
            tidsets[item].add(tid)

    # Filter by minimum support and convert to list of [itemset, tidset]
    frequent_items = []
    for item, tids in tidsets.items():
        if len(tids) >= minsup:
            frequent_items.append([frozenset([item]), tids])

    # Sort by support (ascending) for better pruning efficiency
    frequent_items.sort(key=lambda x: len(x[1]))
    return frequent_items


def charm_extend(P, minsup, closed_itemsets):
    """Recursive CHARM extension using the four properties."""
    # Sort items in P by support
    P.sort(key=lambda x: len(x[1]))

    for i in range(len(P)):
        Xi, Ti = P[i]
        Pi = []
        # Create a copy of Xi to modify based on properties 1 and 2
        curr_Xi = Xi

        # Track indices to remove for Property 1 and 3
        to_remove = set()

        for j in range(i + 1, len(P)):
            Xj, Tj = P[j]
            X_new = curr_Xi | Xj
            T_new = Ti & Tj

            if len(T_new) >= minsup:
                if Ti == Tj:
                    # Property 1: Ti == Tj
                    curr_Xi = X_new
                    to_remove.add(j)
                elif Ti.issubset(Tj):
                    # Property 2: Ti subset Tj
                    curr_Xi = X_new
                elif Tj.issubset(Ti):
                    # Property 3: Tj subset Ti
                    # We store the combined set for the next recursive call
                    Pi.append([X_new, T_new])
                else:
                    # Property 4: Ti != Tj
                    Pi.append([X_new, T_new])

        # Remove elements marked by Property 1
        # Create a filtered list that excludes indices marked for removal
        Pi_filtered = [item for idx, item in enumerate(Pi) if idx not in to_remove]  # Simplified for recursion logic

        if Pi_filtered:
            charm_extend(Pi_filtered, minsup, closed_itemsets)

        # Subsumption check: Add curr_Xi to closed_itemsets if not already covered
        # A set is closed if no superset exists with the same support (TID-set)
        is_subsumed = False
        for c_itemset, c_tidset in closed_itemsets:
            if curr_Xi.issubset(c_itemset) and Ti == c_tidset:
                is_subsumed = True
                break

        if not is_subsumed:
            closed_itemsets.append((curr_Xi, Ti))


def main():
    if len(sys.argv) != 3:
        print("Usage: python charm.py <filename> <MINSUP>")
        sys.exit(1)

    filename = sys.argv[1]
    try:
        minsup = int(sys.argv[2])
    except ValueError:
        print("Error: MINSUP must be an integer.")
        sys.exit(1)

    transactions = load_data(filename)
    initial_p = get_initial_tidsets(transactions, minsup)

    closed_itemsets = []
    charm_extend(initial_p, minsup, closed_itemsets)

    # Sort by support or item count for clean output
    for itemset, tidset in sorted(closed_itemsets, key=lambda x: len(x[1]), reverse=True):
        # Format itemset string: items sorted and space-separated
        item_str = " ".join(sorted(list(itemset)))
        print(f"{item_str} - {len(tidset)}")

    print(len(closed_itemsets))


if __name__ == "__main__":
    main()

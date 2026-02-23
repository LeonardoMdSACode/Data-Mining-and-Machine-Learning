from itertools import combinations


def calculate_ndi_bounds(target_itemset, support_dict):
    """
    Calculates the [l, u] bounds for a target itemset based on subset supports.
    """
    l_bound = 0
    u_bound = float("inf")

    I = target_itemset
    n = len(I)

    # Iterate through all proper subsets J of I
    for r_j in range(n):
        for J_tuple in combinations(I, r_j):
            J = frozenset(J_tuple)

            # Calculate alternating sum: sum_{J subseteq X subset I} (-1)^(|X| - |J|) * f(X)
            sum_val = 0
            diff_set = list(I - J)
            m = len(diff_set)

            # X must contain J and be a proper subset of I
            # We iterate through subsets of (I \ J) excluding the full diff_set
            for r_x_diff in range(m):
                for X_diff_tuple in combinations(diff_set, r_x_diff):
                    X = J.union(X_diff_tuple)
                    support_x = support_dict.get(X, 0)
                    sign = (-1) ** (len(X) - len(J))
                    sum_val += sign * support_x

            # Parity of |I \ J| determines bound type
            if (n - len(J)) % 2 == 0:
                # Lower bound: f(I) >= -sum_val
                l_bound = max(l_bound, -sum_val)
            else:
                # Upper bound: f(I) <= sum_val
                u_bound = min(u_bound, sum_val)

    return int(l_bound), int(u_bound)


def main():
    support_dict = {}

    # Load FILE1: itemsets.txt
    try:
        with open("itemsets.txt", "r") as f:
            for line in f:
                if not line.strip():
                    continue

                # Split from the right to isolate the support value
                # Format: "itemset - support"
                parts = line.rsplit("-", 1)
                if len(parts) < 2:
                    continue

                raw_items = parts[0].strip()
                support = int(parts[1].strip())

                # Handle empty set marker (-1) or empty string
                if raw_items == "-1" or not raw_items:
                    items = frozenset()
                else:
                    items = frozenset(map(int, raw_items.split()))

                support_dict[items] = support
    except FileNotFoundError:
        print("Error: itemsets.txt not found.")
        return
    except ValueError:
        print("Error: Invalid format in itemsets.txt.")
        return

    # Load FILE2: ndi.txt and compute bounds
    try:
        with open("ndi.txt", "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    target_items = frozenset(int(x) for x in line.split())
                except ValueError:
                    print("Error: Invalid format inside ndi.txt.")

                l, u = calculate_ndi_bounds(target_items, support_dict)
                status = "derivable" if l == u else "non-derivable"

                # Format output
                item_str = " ".join(map(str, sorted(list(target_items))))
                print(f"{item_str}: [{l},{u}] {status}")
    except FileNotFoundError:
        print("Error: ndi.txt not found.")
        return


if __name__ == "__main__":
    main()

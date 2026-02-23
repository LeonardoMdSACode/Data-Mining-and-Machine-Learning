import sys


def parse_database(file_path):
    """Parses FASTA-like sequence database file."""
    sequences = []
    current_seq = []

    try:
        with open(file_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if line.startswith(">"):
                    if current_seq:
                        sequences.append("".join(current_seq))
                        current_seq = []
                else:
                    current_seq.append(line)
            if current_seq:
                sequences.append("".join(current_seq))
    except FileNotFoundError:
        print(f"Error: {file_path} not found.")
        sys.exit(1)

    return sequences


def parse_queries(file_path):
    """Parses the list of substrings to search for."""
    try:
        with open(file_path, "r") as f:
            return [stripped for line in f if (stripped := line.strip())]
    except FileNotFoundError:
        print(f"Error: {file_path} not found.")
        sys.exit(1)


def main():
    db_file = "sequencedb.txt"
    query_file = "seqin.txt"

    # Load data
    database = parse_database(db_file)
    queries = parse_queries(query_file)

    # Calculate support
    # Support is defined as the number of sequences containing the substring
    for query in queries:
        support = sum(1 for sequence in database if query in sequence)
        print(f"{query} - {support}")


if __name__ == "__main__":
    main()

class Urna:
    def __init__(self, candidatos: list[str]):
        # Dictionary comprehension is efficient and clear
        self.votos = {nome: 0 for nome in candidatos}

    def votar(self, nomeado: str) -> None:
        try:
            self.votos[nomeado] += 1
        except KeyError:
            # Faster than 'if in' check for very large candidate lists
            print(f'Erro: {nomeado} não é um candidato válido.')

    def resultados(self) -> None:
        # Using f-string formatting and items() is correct
        for nome, total in self.votos.items():
            print(f'{nome}: {total} votos')


# Inicialização com lista de candidatos
eleicao = Urna(["Alice", "Bob", "Charlie"])

# Simulação de votos
eleicao.votar("Alice")
eleicao.votar("Bob")
eleicao.votar("Alice")
eleicao.votar("Desconhecido")  # Irá gerar erro de validação

# Exibição
eleicao.resultados()

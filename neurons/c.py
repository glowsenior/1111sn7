import os
import numpy as np
import json

EMBEDDING_PATH = "../game/utils/word_embeddings.json"


def cosine_similarity(a, b):
    if a is None or b is None:
        return 0.0
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return np.dot(a, b) / (norm_a * norm_b)

def get_embedding(text: str):
    with open(EMBEDDING_PATH, "r", encoding="utf-8") as f:
        LOCAL_EMBEDDINGS = json.load(f)

    word = text.strip().upper()
    if word in LOCAL_EMBEDDINGS:
        return np.array(LOCAL_EMBEDDINGS[word], dtype=np.float32)

def operative(cards: dict, your_team: str, your_clue: str, your_number: int):
    unrevealed = {c["word"] for c in cards if not c["isRevealed"]}
    filtered = []
    for c in cards:
        if isinstance(c, dict) and c.get("word") in unrevealed and c.get("color") == your_team:
            filtered.append(c["word"])
            
    print(f"filtered: {filtered}")
    # filtered = [c["word"] for c in cards if c["word"] in unrevealed and c["color"] == synapse.your_team]
    # remaining_number = synapse.remaining_red if synapse.your_team == "red" else synapse.remaining_blue
    clue = your_clue
    print(f"clue: {clue}")
    
    clue_emb = get_embedding(clue)
    print(f"clue_emb: {clue_emb}")

    board_embs = {word: get_embedding(word) for word in filtered}
    print(f"board_embs: {board_embs}")

    sims = {word: cosine_similarity(clue_emb, emb) for word, emb in board_embs.items()}
    print(f"sims: {sims}")

    ranked = sorted(sims.items(), key=lambda x: x[1], reverse=True)
    print(f"ranked: {ranked}")
    max_guesses = your_number + 1
    guesses = [word for word, _ in ranked[:max_guesses]]
    print(f"guesses: {guesses}")

if __name__ == "__main__":
    cards = [{"word": "BUGLE", "color": "bystander", "isRevealed": False, "wasRecentlyRevealed": False}, {"word": "LINK", "color": "bystander", "isRevealed": False, "wasRecentlyRevealed": False}, {"word": "GAME", "color": "blue", "isRevealed": False, "wasRecentlyRevealed": False}, {"word": "FISH", "color": "red", "isRevealed": False, "wasRecentlyRevealed": False}, {"word": "KEY", "color": "assassin", "isRevealed": False, "wasRecentlyRevealed": False}, {"word": "HOTEL", "color": "blue", "isRevealed": False, "wasRecentlyRevealed": False}, {"word": "SUIT", "color": "bystander", "isRevealed": False, "wasRecentlyRevealed": False}, {"word": "ROME", "color": "blue", "isRevealed": False, "wasRecentlyRevealed": False}, {"word": "GHOST", "color": "bystander", "isRevealed": False, "wasRecentlyRevealed": False}, {"word": "STATE", "color": "red", "isRevealed": False, "wasRecentlyRevealed": False}, {"word": "DRAGON", "color": "blue", "isRevealed": False, "wasRecentlyRevealed": False}, {"word": "LIMOUSINE", "color": "bystander", "isRevealed": False, "wasRecentlyRevealed": False}, {"word": "THEATER", "color": "bystander", "isRevealed": False, "wasRecentlyRevealed": False}, {"word": "SOCK", "color": "red", "isRevealed": False, "wasRecentlyRevealed": False}, {"word": "SPINE", "color": "blue", "isRevealed": False, "wasRecentlyRevealed": False}, {"word": "COMIC", "color": "red", "isRevealed": False, "wasRecentlyRevealed": False}, {"word": "RABBIT", "color": "bystander", "isRevealed": False, "wasRecentlyRevealed": False}, {"word": "PRINCESS", "color": "red", "isRevealed": False, "wasRecentlyRevealed": False}, {"word": "DANCE", "color": "red", "isRevealed": False, "wasRecentlyRevealed": False}, {"word": "GRACE", "color": "blue", "isRevealed": False, "wasRecentlyRevealed": False}, {"word": "CHAIR", "color": "blue", "isRevealed": False, "wasRecentlyRevealed": False}, {"word": "EUROPE", "color": "red", "isRevealed": False, "wasRecentlyRevealed": False}, {"word": "JACK", "color": "blue", "isRevealed": False, "wasRecentlyRevealed": False}, {"word": "PASTE", "color": "red", "isRevealed": False, "wasRecentlyRevealed": False}, {"word": "STAFF", "color": "red", "isRevealed": False, "wasRecentlyRevealed": False}]
    your_team = "red"
    your_clue = "AFRICA"
    your_number = 3
    operative(cards, your_team, your_clue, your_number)
    
# The MIT License (MIT)
# Copyright © 2023 Yuma Rao
# Copyright © 2023 plebgang

# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
# documentation files (the “Software”), to deal in the Software without restriction, including without limitation
# the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software,
# and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all copies or substantial portions of
# the Software.

# THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
# THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
# OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
# DEALINGS IN THE SOFTWARE.

import time
import typing
import json
import ast
import numpy as np
import requests
import bittensor as bt
import os
from dotenv import load_dotenv
import game
from game.utils.game import CardType
from game.utils.spySysPrompt import spySysPrompt
from game.utils.opSysPrompt import opSysPrompt
from collections import Counter
from scipy.spatial.distance import squareform
import scipy.cluster.hierarchy as sch

# Bittensor Miner Template:
from game.protocol import GameSynapse, GameSynapseOutput, Ping

from openai import OpenAI
from openai import (
    AuthenticationError,
    RateLimitError,
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
)

# import base miner class which takes care of most of the boilerplate
from game.base.miner import BaseMinerNeuron

load_dotenv()

CHUTES_API_KEY = "cpk_6ba4d8f9a5f847b0a4bbd1ceeaca30d2.68ade38bc6b258d29800598adc1afb18.k84L4qSucDufPwQY5jCY3Kk1xR20muwe"
CHUTES_BASE_URL= "https://api.chutes.ai/v1"
EMBEDDING_PATH = "../game/utils/word_embeddings.json"

class Miner(BaseMinerNeuron):
    """
    Your miner neuron class. You should use this class to define your miner's behavior. In particular, you should replace the forward function with your own logic. You may also want to override the blacklist and priority functions according to your needs.

    This class inherits from the BaseMinerNeuron class, which in turn inherits from BaseNeuron. The BaseNeuron class takes care of routine tasks such as setting up wallet, subtensor, metagraph, logging directory, parsing config, etc. You can override any of the methods in BaseNeuron if you need to customize the behavior.

    This class provides reasonable default behavior for a miner such as blacklisting unrecognized hotkeys, prioritizing requests based on stake, and forwarding requests to the forward function. If you need to define custom
    """

    def __init__(self, config=None):
        super(Miner, self).__init__(config=config)
        if not self.check_openai_key():
            raise ValueError("Invalid OPENAI_KEY environment variable.")
        
        self.embedding_cache: typing.Dict[str, np.ndarray] = {}

        self.axon.attach(
            forward_fn=self.forward,
            blacklist_fn=self.blacklist,
        ).attach(
            forward_fn=self.pong,
            blacklist_fn=self.blacklist_ping,
        )
        
    def check_openai_key(self):
        retries = 3
        timeout = 5
        client = OpenAI(timeout=timeout, api_key=os.environ.get("OPENAI_KEY"))
        last_err = None

        for attempt in range(retries + 1):
            try:
                _ = client.responses.create(
                    model="gpt-4o",
                    input="api key test",
                    max_output_tokens=16,
                )
                return True
            except AuthenticationError as e:
                bt.logging.error(f"AUTH ERROR: {e}")
                return False
            except (
                RateLimitError,
                APIConnectionError,
                APITimeoutError,
                APIStatusError,
            ) as e:
                last_err = e
                if attempt < retries:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                break
            except Exception as e:  # safety net
                last_err = e
                break
        if last_err:
            bt.logging.error(f"FAILED: {last_err}")
            return False
        return True


    # Simple cosine similarity
    def cosine_similarity(self, a, b):
        if a is None or b is None:
            return 0.0
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return np.dot(a, b) / (norm_a * norm_b)
    
    def get_embedding(self, text: typing.Union[str, typing.List[str]]) -> typing.Union[np.ndarray, typing.Dict[str, np.ndarray]]:
        client = OpenAI(api_key=os.environ.get("OPENAI_KEY"))
        if isinstance(text, str):
            if text in self.embedding_cache:
                return self.embedding_cache[text]
            inputs = [text]
            is_single = True
        else:
            # Filter only uncached texts
            uncached = [t for t in text if t not in self.embedding_cache]
            if not uncached:
                return {t: self.embedding_cache[t] for t in text}
            inputs = uncached
            is_single = False

        try:
            resp = client.embeddings.create(
                model="text-embedding-3-small",
                input=inputs
            )
            for i, word in enumerate(inputs):
                emb = np.array(resp.data[i].embedding, dtype=np.float32)
                self.embedding_cache[word] = emb

            if is_single:
                return self.embedding_cache[text]                    # ← RETURNS np.ndarray
            else:
                return {word: self.embedding_cache[word] for word in inputs}  # ← RETURNS dict
        except Exception as e:
            bt.logging.error(f"Embedding failed: {e}")
            zero_vec = np.zeros(1536, dtype=np.float32)
            if is_single:
                self.embedding_cache[text] = zero_vec
                return zero_vec
            else:
                for word in inputs:
                    self.embedding_cache[word] = zero_vec
                return {word: zero_vec for word in inputs}
            
    def ai_spymaster(self, board: list, team: str) -> dict:

        def get_gpt5_response(messages, effort="minimal"):
            try:
                result = OpenAI(api_key=os.environ.get("OPENAI_KEY")).responses.create(
                    model="gpt-5",
                    input=messages,
                    reasoning={"effort": effort},  # Optional: control reasoning effort
                )
                return result.output_text
            except Exception as e:
                bt.logging.error(f"Error fetching response from GPT-5: {e}")
                bt.logging.debug(
                    f"Messages sent to GPT-5: {json.dumps(messages, indent=2)}"
                )
                return None
        
        cards = [
            {"word": c.word, "color": c.color, "is_revealed": c.is_revealed} for c in board
        ]

        own_unrevealed = [c["word"] for c in cards if c["color"] == team and not c["is_revealed"]]
        opp_unrevealed = [c["word"] for c in cards if c["color"] != team and c["color"] not in ("bystander", "assassin") and not c["is_revealed"]]
        bystanders = [c["word"] for c in cards if c["color"] == "bystander" and not c["is_revealed"]]
        assassins = [c["word"] for c in cards if c["color"] == "assassin" and not c["is_revealed"]]        
        danger_words = [c["word"] for c in cards if c["color"] != team and not c["is_revealed"]]

        # danger = opponent + bystander + assassin
        bt.logging.info(f"own_unrevealed: {own_unrevealed}")
        bt.logging.info(f"danger_words: {danger_words}")

        if not own_unrevealed:
            return {"clue": "PASS", "number": 0, "reasoning": "No cards left"}

        try:
            user_content = f"""
            ### Current Game State
            Your Team: team
            Your Role: spymaster
            Own Cards Left to Guess: {own_unrevealed}
            Opponent Cards Left to Guess: {opp_unrevealed}
            Bystanders: {bystanders}
            Assassins: {assassins}

            Board: {cards}

            """
            
            messages = []
            messages.append({ "role": "system", "content": spySysPrompt })
            messages.append({ "role": "user", "content": user_content })
            response_str = get_gpt5_response(
                messages
            )

            response_dict = json.loads(response_str)
            if "clue" in response_dict:
                clue = response_dict["clue"]
            else:
                clue = None
            if "number" in response_dict:
                number = response_dict["number"]
            else:
                number = None
            if "reasoning" in response_dict:
                reasoning = response_dict["reasoning"]
            else:
                reasoning = None

        except Exception as e:
            bt.logging.error(f"Error generating clue: {e}")
            clue = "JACKPOT" if number >= 3 else "LINK"
            reasoning = "Error generating clue"
            bt.logging.info(
                f"clue: {clue}, number: {number}, reasoning: {reasoning}")
            return {"clue": "CLUE", "number": "NUMBER", "reasoning": "REASONEING", "guesses": []}

        bt.logging.info(f"clue: {clue}, number: {number}, reasoning: {reasoning}")
        return {
            "clue": clue,
            "number": number,
            "reasoning": reasoning,
            "guesses": []                      # spymaster never guesses
        }

    def ai_operative_turn(self, clue: str, clue_number: int, board: list):
        """
        Determines the top guesses for an operative based on a clue.

        Args:
            clue (str): The spymaster's clue.
            clue_number (int): The number of cards intended by the clue.
            board (list of CardType or dict): The current game board.

        Returns:
            dict: Contains 'reasoning' (str) and 'guesses' (list of words)
        """
        # Normalize board to dicts
        normalized_board = [
            {"word": c.word, "is_revealed": c.is_revealed} if hasattr(c, "word") else c
            for c in board
        ]
        bt.logging.info(f"normalized_board: {normalized_board}")
        unrevealed = [c for c in normalized_board if not c["is_revealed"]]
        clue_emb = self.get_embedding(clue)
        board_embs = {c["word"]: self.get_embedding(c["word"]) for c in unrevealed}
        sims = {word: self.cosine_similarity(clue_emb, emb) for word, emb in board_embs.items()}
        ranked = sorted(sims.items(), key=lambda x: x[1], reverse=True)
        max_guesses = clue_number + 1
        guesses = [word for word, _ in ranked[:max_guesses]]

        reasoning = (
            f"I received the clue '{clue}' ({clue_number}). "
            f"I'll look for unrevealed words most semantically related to it. "
            f"Top matches are {', '.join(guesses)}."
        )

        return {"reasoning": reasoning, "guesses": guesses}


    def load_cards_info(self, hotkey: str) -> typing.Tuple[typing.List[dict], bool]:
        """
        Loads previously saved card information from disk.

        ```
        Args:
            hotkey (str): Validator hotkey used to locate saved card file.

        Returns:
            tuple: (cards list, is_loaded flag)
        """
        try:
            filepath = f"neurons/5GBs_{hotkey}"
            if not os.path.exists(filepath):
                return [], False

            with open(filepath, "r") as f:
                data = json.load(f)

            timestamp = data.get("timestamp", 0)
            cards = data.get("card", [])

            if time.time() - timestamp > 360:
                return [], False

            bt.logging.info(f"Loaded cards for hotkey {hotkey}, age: {time.time() - timestamp:.2f}s")
            return cards, True
        except Exception as e:
            bt.logging.error(f"Failed to load cards for hotkey {hotkey}: {e}")
            return [], False

    async def pong(self, synapse: Ping) -> Ping:
        """
        Responds to a Ping with a Pong response, indicating the miner's availability.

        Args:
            synapse (Ping): The incoming ping synapse from a validator.

        Returns:
            Ping: The response synapse with the is_available field set to True.
        """
        bt.logging.info("💌 Received Ping request")
        bt.logging.info(f"Validator Key: {synapse.dendrite.hotkey}")

        synapse.is_available = True
        return synapse

    async def forward(
        self, synapse: game.protocol.GameSynapse
    ) -> game.protocol.GameSynapse:
        """
        Handles the incoming 'GameSynapse' by executing a series of operations based on the game state.
        This method should be customized to implement the specific logic required for the miner's function.

        Args:
            synapse (game.protocol.GameSynapse): The synapse object containing the game state data.

        Returns:
            game.protocol.GameSynapse: The synapse object with updated fields based on the miner's processing logic.

        The 'forward' function is a template and should be tailored to fit the miner's specific operational needs.
        This method illustrates a basic framework for processing game-related data.
        """

        bt.logging.info("💌 Received GameSynapse request")
        bt.logging.info(f"Validator Key: {synapse.dendrite.hotkey}")

        reveal_colors = (synapse.your_role == "spymaster")
        board = [
            {
                "word": c.word,
                "color": c.color if reveal_colors else None,
                "is_revealed": c.is_revealed,
            }
            for c in synapse.cards
        ]

        guesses = []
        clue = None
        number = None
        reasoning = ""

        if synapse.your_role == "operative":
            cards, isLoaded = self.load_cards_info(synapse.dendrite.hotkey)
            bt.logging.info(f"load_cards_info: {cards}")
            bt.logging.info(f"isLoaded: {isLoaded}")

            if isLoaded and cards:
                unrevealed = {c["word"] for c in board if not c["is_revealed"]}
                filtered = [c["word"] for c in cards if c["word"] in unrevealed and c["color"] == synapse.your_team]
                clue_emb = self.get_embedding(synapse.your_clue)
                board_embs = {word: self.get_embedding(word) for word in filtered}
                sims = {word: self.cosine_similarity(clue_emb, emb) for word, emb in board_embs.items()}
                ranked = sorted(sims.items(), key=lambda x: x[1], reverse=True)
                max_guesses = synapse.your_number + 1
                guesses = [word for word, _ in ranked[:max_guesses]]
            else:
                result = self.ai_operative_turn(synapse.your_clue or "", synapse.your_number or 0, synapse.cards)
                bt.logging.info(f"result: {result}")
                guesses = result.get("guesses", [])
                reasoning = result.get("reasoning")
        else:
            bt.logging.info(f"Cards_spy: {synapse.cards}")
            result = self.ai_spymaster(synapse.cards, synapse.your_team)
            bt.logging.info(f"Spymaster Result: {result}")
            clue = result.get("clue")
            number = result.get("number")
            reasoning = result.get("reasoning", "")
            guesses = result.get("guesses", [])  # Spymaster does not guess
        
        synapse.output = GameSynapseOutput(clue_text=clue, number=number, reasoning=reasoning, guesses=guesses)
        bt.logging.info(f"🚀 Processed GameSynapse output: {synapse.output}")

        return synapse

    async def _blacklist(self, synapse: bt.Synapse) -> typing.Tuple[bool, str]:
        """
        Evaluates whether an incoming request should be blacklisted and ignored based on predefined security criteria.

        The blacklist function operates before the synapse data is deserialized, utilizing request headers to make
        decisions. This preemptive check is crucial to conserve resources by filtering out requests that will not
        be processed.

        Args:
            synapse (game.protocol.GameSynapse): A synapse object derived from the incoming request's headers.

        Returns:
            Tuple[bool, str]: A tuple where the first element is a boolean indicating if the synapse's hotkey is
                              blacklisted, and the second element is a string explaining the reason.

        This function serves as a security measure to prevent unnecessary processing of undesirable requests. It is
        advisable to enhance this function with checks for entity registration, validator status, and adequate stake
        before synapse data deserialization to reduce processing load.

        Suggested blacklist criteria:
        - Reject requests if the hotkey is not a registered entity in the metagraph.
        - Consider blacklisting entities that are not validators or lack sufficient stake.

        In practice, it is prudent to blacklist requests from non-validators or entities with insufficient stake.
        This can be verified using metagraph.S and metagraph.validator_permit. The sender's uid can be obtained via
        metagraph.hotkeys.index(synapse.dendrite.hotkey).

        If none of the blacklist conditions are met, the request should proceed to further processing.
        """

        if synapse.dendrite is None or synapse.dendrite.hotkey is None:
            bt.logging.warning("Received a request without a dendrite or hotkey.")
            return True, "Missing dendrite or hotkey"

        # TODO(developer): Define how miners should blacklist requests.
        uid = self.metagraph.hotkeys.index(synapse.dendrite.hotkey)
        if (
            not self.config.blacklist.allow_non_registered
            and synapse.dendrite.hotkey not in self.metagraph.hotkeys
        ):
            # Ignore requests from un-registered entities.
            bt.logging.debug(
                f"Blacklisting un-registered hotkey {synapse.dendrite.hotkey}"
            )
            return True, "Unrecognized hotkey"
        # Pass if owner of the subnet is the sender
        if uid == 0:
            bt.logging.debug(f"Not Blacklisting owner hotkey {synapse.dendrite.hotkey}")
            return False, "Owner hotkey"
        if self.config.blacklist.force_validator_permit:
            # If the config is set to force validator permit, then we should only allow requests from validators.
            if not self.metagraph.validator_permit[uid]:
                bt.logging.debug(
                    f"Blacklisting a request from non-validator hotkey {synapse.dendrite.hotkey}"
                )
                return True, "Non-validator hotkey"
        # TODO: enable this in mainnet
        stake = self.metagraph.S[uid].item()
        if stake < self.config.blacklist.minimum_stake_requirement:
            return True, "pubkey stake below min_allowed_stake"

        bt.logging.debug(
            f"Not Blacklisting recognized hotkey {synapse.dendrite.hotkey}"
        )

        return False, "Hotkey recognized!"

    async def blacklist(
        self, synapse: game.protocol.GameSynapse
    ) -> typing.Tuple[bool, str]:
        return await self._blacklist(synapse)

    async def blacklist_ping(self, synapse: Ping) -> typing.Tuple[bool, str]:
        return await self._blacklist(synapse)

    async def priority(self, synapse: game.protocol.GameSynapse) -> float:
        """
        The priority function is responsible for determining the sequence in which requests are processed. Requests
        deemed more valuable or of higher priority are handled before others. It is crucial to carefully design your
        own priority mechanism.

        This current implementation calculates priority for incoming requests based on the stake of the calling entity
        within the metagraph.

        Args:
            synapse (game.protocol.GameSynapse): The synapse object containing metadata about the incoming request.

        Returns:
            float: A priority score calculated from the stake of the calling entity.

        Miners may receive requests from multiple entities simultaneously. This function decides which request should
        be prioritized. Higher priority values mean the request is processed sooner, while lower values mean it is
        processed later.

        Example priority logic:
        - Entities with a higher stake receive a higher priority score.
        """
        if synapse.dendrite is None or synapse.dendrite.hotkey is None:
            bt.logging.warning("Received a request without a dendrite or hotkey.")
            return 0.0

        # TODO(developer): Define how miners should prioritize requests.
        caller_uid = self.metagraph.hotkeys.index(
            synapse.dendrite.hotkey
        )  # Get the caller index.
        priority = float(
            self.metagraph.S[caller_uid]
        )  # Return the stake as the priority.
        bt.logging.trace(
            f"Prioritizing {synapse.dendrite.hotkey} with value: {priority}"
        )
        return priority


# This is the main function, which runs the miner.
if __name__ == "__main__":
    try:
        with Miner() as miner:
            while True:
                bt.logging.info(f"Miner running... {time.time()}")
                time.sleep(10)
    except Exception as e:
        bt.logging.error(f"Miner failed with exception: {e}")
        bt.logging.info(f"Miner exiting...")

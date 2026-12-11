"""Squid Game mode tests. Run from the project root: python -m unittest"""

import time
import unittest

import numpy as np

from app import app
from engine import game


def person(tid, x=100):
    """One tracked person (100x200 px box) at horizontal position x."""
    return [x, 100, x + 100, 300, tid]


def frame(*people):
    return game.update(np.array(people, dtype=float).reshape(-1, 5))


class GameModeTest(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()
        self._clear()

    def tearDown(self):
        self._clear()

    @staticmethod
    def _clear():
        game.reset()
        game.set_game_mode(False)
        game.players.clear()
        game.configure()

    def set_mode(self, enabled):
        return self.client.post("/game/mode", json={"enabled": enabled})

    def test_endpoint_switches_mode(self):
        res = self.set_mode(True)
        self.assertEqual(res.status_code, 200)
        self.assertTrue(res.get_json()["status"]["game_mode_enabled"])
        res = self.set_mode(False)
        self.assertFalse(res.get_json()["status"]["game_mode_enabled"])

    def test_endpoint_rejects_bad_input(self):
        for body in ({}, {"enabled": "false"}, {"enabled": 1}, []):
            res = self.client.post("/game/mode", json=body)
            self.assertEqual(res.status_code, 400, body)
        self.assertFalse(game.get_status()["game_mode_enabled"])

    def test_people_already_in_view_become_numbered_players(self):
        frame(person(7), person(9, 400))
        self.set_mode(True)
        got = {p["name"]: p["player_number"] for p in game.players.values()}
        self.assertEqual(got, {"Player 1": 1, "Player 2": 2})

    def test_restart_does_not_duplicate_player_numbers(self):
        self.set_mode(True)
        frame(person(1), person(2, 400))
        self.client.post("/game/start")
        frame(person(1), person(2, 400), person(3, 900))
        numbers = sorted(p["player_number"] for p in game.players.values())
        self.assertEqual(numbers, [1, 2, 3])

    def test_recognised_face_keeps_its_name(self):
        frame(person(1))
        game.assign_name(1, "Alice")
        self.set_mode(True)
        self.assertEqual(game.players[1]["name"], "Alice")
        self.assertEqual(game.players[1]["player_number"], 1)

    def test_moving_during_freeze_eliminates_only_the_mover(self):
        self.set_mode(True)
        self.client.post("/game/start")
        frame(person(1), person(2, 400))
        self.client.post("/game/freeze")
        frame(person(1), person(2, 400))
        events = frame(person(1, 160), person(2, 400))
        self.assertEqual([e["type"] for e in events], ["Eliminated"])
        self.assertEqual(game.players[1]["status"], "eliminated")
        self.assertEqual(game.players[2]["status"], "alive")

    def test_lights_alternate(self):
        game.configure(movement_duration=1, freeze_duration=1)
        self.client.post("/game/start")
        self.assertFalse(game.freeze_mode)
        time.sleep(1.4)
        self.assertTrue(game.freeze_mode)
        time.sleep(1.0)
        self.assertFalse(game.freeze_mode)

    def test_normal_mode_stops_game_and_clears_game_state(self):
        self.set_mode(True)
        frame(person(1))
        self.client.post("/game/start")
        game.players[1]["status"] = "eliminated"
        self.set_mode(False)
        status = game.get_status()
        self.assertFalse(status["game_active"])
        self.assertFalse(game._timer_thread.is_alive())
        self.assertEqual(status["players"]["1"]["name"], "ID1")
        self.assertEqual(status["players"]["1"]["status"], "alive")
        self.assertEqual(status["winners"], [])


if __name__ == "__main__":
    unittest.main()

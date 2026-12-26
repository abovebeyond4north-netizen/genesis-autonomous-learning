"""Connection ownership before run_plan can enter its cleanup block."""
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from genesis import autodev


class ControllerConnectionTests(unittest.TestCase):
    def test_failed_setup_closes_connection_and_preserves_error(self):
        connect = sqlite3.connect
        busy = sqlite3.OperationalError("busy")
        busy.sqlite_errorcode = sqlite3.SQLITE_BUSY
        for failure in (None, KeyboardInterrupt(), busy):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as root:
                state = Path(root) / "state"
                invalid = b"invalid synthetic state" * 32
                if failure is None:
                    state.write_bytes(invalid)

                class Connection(sqlite3.Connection):
                    def execute(self, sql, *args):
                        if failure is not None:
                            raise failure
                        return super().execute(sql, *args)

                db = connect(state, factory=Connection, isolation_level=None)
                try:
                    with patch.object(sqlite3, "connect", return_value=db):
                        if failure is None:
                            with self.assertRaises(sqlite3.DatabaseError) as caught:
                                autodev._connect(state)
                            self.assertEqual(caught.exception.sqlite_errorcode, sqlite3.SQLITE_NOTADB)
                            self.assertEqual(state.read_bytes(), invalid)
                        elif failure is busy:
                            with self.assertRaisesRegex(RuntimeError, "Another controller") as caught:
                                autodev._connect(state)
                            self.assertIs(caught.exception.__cause__, busy)
                        else:
                            with self.assertRaises(KeyboardInterrupt) as caught:
                                autodev._connect(state)
                            self.assertIs(caught.exception, failure)
                    with self.assertRaises(sqlite3.ProgrammingError):
                        db.cursor()
                finally:
                    db.close()

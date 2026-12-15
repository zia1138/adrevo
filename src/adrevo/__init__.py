"""Evolve Harbor tasks with parallel Ray workers.

Start with AdrevoDriver.run_ray in driver.py for the lifetime of a run.
Follow run_worker in agents.py for one worker's loop and
ProgramDatabase.complete_trial in database.py for the search decisions.
"""

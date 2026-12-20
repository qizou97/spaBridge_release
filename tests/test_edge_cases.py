"""Regression tests for edge cases that failed in the reference implementation."""
from __future__ import annotations

import logging

import numpy as np
import pytest

import spabridge as sb
from spabridge.geometry import build_niches, neighbor_mean, spatial_neighbors

from .conftest import simulated_section


def test_final_batch_of_one_cell():
    """65 cells with batches of 64 leave a final batch of one cell, which batch normalization cannot train on."""
    rng = np.random.default_rng(0)
    a, b = simulated_section(rng, "A", 65, 4), simulated_section(rng, "B", 100, 3)
    completed_a, completed_b = sb.complete_sections(
        a, b, translation=sb.TranslationConfig(n_neighbors=8, epochs=2, batch_size=64, precision="32"),
        pairing=sb.PairingConfig(n_candidates=10), device="cpu")
    assert np.isfinite(completed_a.X).all() and np.isfinite(completed_b.X).all()


def test_tiny_sections_cap_stage2_neighbours(caplog):
    """Stage 2 defaults to 10 within-section neighbours; sections of 8 and 9 cells cap them."""
    rng = np.random.default_rng(1)
    a, b = simulated_section(rng, "A", 8, 4), simulated_section(rng, "B", 9, 3)
    with caplog.at_level(logging.WARNING, logger="spabridge"):
        completed_a, completed_b = sb.complete_sections(
            a, b, translation=sb.TranslationConfig(n_neighbors=4, epochs=1, batch_size=64, precision="32"),
            device="cpu")
    assert completed_a.shape == (8, 7) and completed_b.shape == (9, 7)
    assert np.isfinite(completed_a.X).all() and np.isfinite(completed_b.X).all()
    assert "Capping 10 neighbours at 7" in caplog.text


def test_too_many_geometry_neighbours():
    rng = np.random.default_rng(2)
    a, b = simulated_section(rng, "A", 30, 4), simulated_section(rng, "B", 40, 3)
    with pytest.raises(ValueError, match=r"n_neighbors \(30\) must be smaller"):
        sb.complete_sections(a, b, translation=sb.TranslationConfig(n_neighbors=30), device="cpu")


def test_duplicated_coordinates_exclude_self():
    """Four cells at each location: a cell's three nearest other cells are its duplicates, never itself."""
    rng = np.random.default_rng(3)
    coords = np.repeat(rng.uniform(0, 10, (20, 2)), 4, axis=0)
    idx = spatial_neighbors(coords, 3)
    rows = np.arange(len(coords))
    assert not (idx == rows[:, None]).any()
    np.testing.assert_array_equal(np.sort(idx, axis=1) // 4, np.repeat(rows[:, None] // 4, 3, axis=1))
    values = rows[:, None].astype(float)
    expected = (values.reshape(20, 4).sum(1, keepdims=True).repeat(4, axis=0) - values) / 3
    np.testing.assert_allclose(neighbor_mean(values, coords, 3), expected)


def test_duplicated_coordinates_niches():
    rng = np.random.default_rng(4)
    coords = np.vstack([rng.uniform(0, 10, (50, 2)), np.zeros((3, 2))])
    offsets = build_niches(coords, 5)
    assert offsets.shape == (53, 5, 2) and np.isfinite(offsets).all()
    with pytest.raises(ValueError, match="median nearest-neighbour distance is zero"):
        build_niches(np.repeat(coords, 2, axis=0), 5)

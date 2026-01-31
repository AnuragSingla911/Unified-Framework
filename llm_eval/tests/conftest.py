"""Pytest configuration and fixtures."""

import pytest
import os


@pytest.fixture(autouse=True)
def set_test_env():
    """Set test environment variables."""
    os.environ["OPENAI_API_KEY"] = "test-key-123"
    os.environ["ANTHROPIC_API_KEY"] = "test-key-456"


@pytest.fixture
def seed():
    """Random seed for reproducibility."""
    return 42


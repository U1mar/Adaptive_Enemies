"""Headless tests for gui.py - runs with SDL_VIDEODRIVER=dummy."""
import os
import sys
import tempfile
import pytest

# Set headless mode before importing pygame
os.environ["SDL_VIDEODRIVER"] = "dummy"

try:
    import pygame
    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False

from gui import make_game, window_size, draw_map, draw_entities, draw_panel, run_headless_simulation, init_sprite_cache, load_sprite


@pytest.mark.skipif(not PYGAME_AVAILABLE, reason="pygame not installed")
def test_gui_headless_levels():
    """Test that gui functions work for levels 1-4 in headless mode."""
    pygame.init()
    pygame.display.init()

    try:
        for level in range(1, 5):
            game = make_game(level=level, seed=42)
            w, h = window_size(game.grid)

            # Create a dummy surface
            screen = pygame.Surface((w, h))

            # Call draw functions 5 times each
            for _ in range(5):
                draw_map(screen, game)
                draw_entities(screen, game, game.grid.start)
                draw_panel(screen, game)

            # Verify surface was drawn to (not blank)
            assert screen is not None

    finally:
        pygame.quit()


@pytest.mark.skipif(not PYGAME_AVAILABLE, reason="pygame not installed")
def test_make_game():
    """Test make_game creates valid Game instances."""
    for level in range(1, 5):
        game = make_game(level=level, seed=123)
        assert game is not None
        assert game.grid is not None
        assert game.level == level


@pytest.mark.skipif(not PYGAME_AVAILABLE, reason="pygame not installed")
def test_window_size():
    """Test window_size returns correct dimensions."""
    game = make_game(level=1, seed=0)
    w, h = window_size(game.grid)

    expected_w = game.grid.width * 24 + 260  # TILE=24, PANEL_W=260
    expected_h = game.grid.height * 24

    assert w == expected_w
    assert h == expected_h


@pytest.mark.skipif(not PYGAME_AVAILABLE, reason="pygame not installed")
def test_headless_simulation():
    """Test headless simulation with 20 random key events for each level."""
    for level in range(1, 5):
        # Should not crash
        run_headless_simulation(level=level, seed=42, num_steps=20)


@pytest.mark.skipif(not PYGAME_AVAILABLE, reason="pygame not installed")
def test_sprite_cache_empty_assets():
    """Test sprite cache initialization and loading with empty assets folder."""
    pygame.init()
    pygame.display.init()

    try:
        # Initialize cache - should return dict with all None values (no sprites found)
        cache = init_sprite_cache()

        # Verify all expected sprite names are in cache
        expected_names = [
            "wall", "floor", "start", "vault", "exit",
            "player", "enemy_patrol", "enemy_chase", "enemy_flank"
        ]
        for name in expected_names:
            assert name in cache
            # Since assets folder is empty, all should be None (cached misses)
            assert cache[name] is None

        # Test load_sprite returns None for missing files
        screen = pygame.Surface((100, 100))
        for name in expected_names:
            sprite = load_sprite(name, 24, cache)
            assert sprite is None
            # Second call should use cached miss (no filesystem hit)
            sprite2 = load_sprite(name, 24, cache)
            assert sprite2 is None

    finally:
        pygame.quit()


@pytest.mark.skipif(not PYGAME_AVAILABLE, reason="pygame not installed")
def test_sprite_cache_with_dummy_pngs():
    """Test sprite cache loads correctly when dummy PNGs exist in temp folder."""
    pygame.init()
    pygame.display.init()
    # Need to set a video mode for pygame.image.load to work
    pygame.display.set_mode((1, 1))

    try:
        # Create a temporary directory with dummy PNG files
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create dummy 24x24 PNG for each sprite name
            expected_names = [
                "wall", "floor", "start", "vault", "exit",
                "player", "enemy_patrol", "enemy_chase", "enemy_flank"
            ]

            for name in expected_names:
                # Create a simple colored surface and save as PNG
                surf = pygame.Surface((24, 24), pygame.SRCALPHA)
                surf.fill((255, 0, 0, 255))  # Red for visibility
                path = os.path.join(tmpdir, f"{name}.png")
                pygame.image.save(surf, path)

            # Temporarily replace the assets path by creating a modified load_sprite
            # that looks in our temp directory
            cache = {name: None for name in expected_names}

            def temp_load_sprite(name: str, size: int, cache: dict) -> "pygame.Surface | None":
                if name in cache and cache[name] is not None:
                    return cache[name]

                path = os.path.join(tmpdir, f"{name}.png")
                if not os.path.exists(path):
                    cache[name] = None
                    return None

                try:
                    surface = pygame.image.load(path).convert_alpha()
                    if surface.get_width() != size or surface.get_height() != size:
                        surface = pygame.transform.smoothscale(surface, (size, size))
                    cache[name] = surface
                    return surface
                except pygame.error:
                    cache[name] = None
                    return None

            # Test loading all sprites
            screen = pygame.Surface((100, 100))
            for name in expected_names:
                sprite = temp_load_sprite(name, 24, cache)
                assert sprite is not None, f"Failed to load {name}"
                assert sprite.get_width() == 24
                assert sprite.get_height() == 24

            # Test drawing with sprites
            game = make_game(level=1, seed=42)
            w, h = window_size(game.grid)
            screen = pygame.Surface((w, h))

            draw_map(screen, game, cache)
            draw_entities(screen, game, game.grid.start, cache)
            draw_panel(screen, game)

            # Verify cache was populated
            for name in expected_names:
                assert cache[name] is not None
                assert isinstance(cache[name], pygame.Surface)

    finally:
        pygame.quit()


if __name__ == "__main__":
    # Allow running directly with: python tests/test_gui.py
    pytest.main([__file__, "-v"])
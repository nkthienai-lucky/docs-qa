from __future__ import annotations

import inspect
import warnings

import gradio as gr

from docsqa.ui import build_ui, launch_ui


def test_build_ui_does_not_emit_gradio_css_deprecation() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        app = build_ui("http://127.0.0.1:8000")

    assert not any("css" in str(warning.message).lower() for warning in caught)
    assert "<style>" in (app.head or "")
    assert "--body-text-size" in (app.head or "")


def test_launch_kwargs_fit_real_gradio_launch_signature() -> None:
    class LaunchCapture:
        def __init__(self) -> None:
            self.kwargs = None

        def launch(self, **kwargs):
            self.kwargs = kwargs
            return kwargs

    app = LaunchCapture()

    result = launch_ui(app)

    assert result == app.kwargs
    parameters = inspect.signature(gr.Blocks.launch).parameters
    assert "css" not in result
    assert all(key in parameters for key in result)

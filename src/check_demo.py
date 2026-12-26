"""Exercise the local Streamlit UI without starting a browser."""
from utils import ROOT
from streamlit.testing.v1 import AppTest


if __name__ == "__main__":
    app = AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=240).run()
    assert not app.exception, app.exception
    assert len(app.selectbox[0].options) == 270
    assert len(app.get("download_button")) == 1
    assert len(app.table[0].value) == 6
    app.selectbox[0].select_index(100)
    app.slider[0].set_value(0.5).run()
    assert not app.exception, app.exception
    assert len(app.get("download_button")) == 1
    print("Demo passed: sample selection, six class scores, threshold and download control.")

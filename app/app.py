
import streamlit as st
from pathlib import Path

# Import sidebar
from components.sidebar import render_sidebar

# Import all application pages
from views.dashboard import render_dashboard
from views.abbreviation import render_abbreviation
from views.simplification import render_simplification
from views.performance import render_performance
from views.system_info import render_system_info


# Application configuration
st.set_page_config(
    page_title="Healthcare SLM",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Application directory
APP_DIR = Path(__file__).resolve().parent


# Load custom CSS
def load_css():

    css_path = APP_DIR / "assets" / "style.css"

    if css_path.is_file():

        with open(css_path, "r", encoding="utf-8") as file:

            st.markdown(
                f"<style>{file.read()}</style>",
                unsafe_allow_html=True
            )

    else:

        st.warning("Custom CSS file not found.")


# Main application
def main():

    # Apply custom styling
    load_css()

    # Render sidebar navigation
    selected_page = render_sidebar()

    # Clinical safety notice
    st.warning(
        "Research prototype only. Do not enter real "
        "patient information. All clinical outputs "
        "require qualified clinician review."
    )

    # Page routing
    pages = {
        "🏠 Dashboard": render_dashboard,

        "🩺 Abbreviation Resolver":
            render_abbreviation,

        "🌐 Instruction Simplifier":
            render_simplification,

        "📊 Model Performance":
            render_performance,

        "⚙️ System Information":
            render_system_info
    }

    # Render selected page
    page_function = pages.get(
        selected_page,
        render_dashboard
    )

    page_function()


# Application entry point
if __name__ == "__main__":

    main()

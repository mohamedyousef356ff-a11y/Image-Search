import gradio as gr
import uvicorn
from PIL import Image

from api import app as fastapi_app, state
from search_engine import search_similar


def ui_search(image: Image.Image | None, top_k: int):
    if image is None:
        return []
    matches = search_similar(
        image,
        state["model"],
        state["preprocess"],
        state["index"],
        state["mapping"],
        top_k=int(top_k),
    )
    gallery = []
    for item in matches:
        caption = f"#{item['rank']} | Similarity: {item['similarity']:.1%}"
        gallery.append((item["path"], caption))
    return gallery


with gr.Blocks(title="Image Search API") as demo:
    gr.Markdown(
        "# Visual Product Image Search (API + UI)\n"
        "REST API endpoints are live at `/docs`, `/health`, `/metrics`, and `POST /search`."
    )
    with gr.Row():
        with gr.Column(scale=1):
            inp_img = gr.Image(type="pil", label="Upload a product image")
            inp_k = gr.Slider(minimum=1, maximum=10, value=5, step=1, label="Number of similar results")
            btn = gr.Button("Search", variant="primary")
        with gr.Column(scale=2):
            out_gallery = gr.Gallery(label="Similar Products", columns=5, object_fit="contain")
    btn.click(fn=ui_search, inputs=[inp_img, inp_k], outputs=out_gallery)

fastapi_app.router.routes = [
    route for route in fastapi_app.router.routes if getattr(route, "path", None) != "/"
]
app = gr.mount_gradio_app(fastapi_app, demo, path="/")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)

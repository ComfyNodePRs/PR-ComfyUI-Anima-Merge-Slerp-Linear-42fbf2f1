// Shows what a layer does while the pointer is on its slider, or while it is being dragged.
// The panel sits beside the node and lets every pointer event through.
import { app } from "../../scripts/app.js";

const NODE = "ModelMergeAnima";
const GAP = 10;
const MARGIN = 8;
const DIALOG = ".graphdialog, .p-dialog";

let texts = null;
let current = null; // { name, anchor() -> { row, node } or null }
let dragging = false;
let panel = null;
let frame = 0;

function language() {
    const locale = String(app.ui?.settings?.getSettingValue("Comfy.Locale") || navigator.language || "en");
    if (/^zh[-_](TW|HK|MO|Hant)/i.test(locale)) return "zh-TW";
    if (/^zh/i.test(locale)) return "zh";
    return /^ja/i.test(locale) ? "ja" : "en";
}

const isLayer = (name) => Boolean(texts?.en.layers[name]);

// Nodes 2.0: every widget row is an element
function domTarget(element) {
    const row = element.closest?.('[data-testid="node-widget"][data-widget-name]');
    const box = row?.closest("[data-node-id]");
    if (!box || !isLayer(row.dataset.widgetName)) return null;
    const graph = app.canvas.graph;
    const node = graph.getNodeById(box.dataset.nodeId) ?? graph.getNodeById(Number(box.dataset.nodeId));
    if (node?.comfyClass !== NODE) return null;
    return {
        name: row.dataset.widgetName,
        anchor: () =>
            row.isConnected ? { row: row.getBoundingClientRect(), node: box.getBoundingClientRect() } : null,
    };
}

// classic canvas: widgets are painted, so find the row from the graph position
function canvasTarget(event) {
    if (event.target !== app.canvas.canvas) return null;
    const [x, y] = app.canvas.convertEventToCanvasOffset(event);
    const node = app.canvas.graph.getNodeOnPos(x, y);
    if (node?.comfyClass !== NODE || node.flags?.collapsed) return null;
    const height = globalThis.LiteGraph.NODE_WIDGET_HEIGHT;
    const widget = node.widgets?.find((w) => y >= node.pos[1] + w.last_y && y <= node.pos[1] + w.last_y + height);
    if (!widget || !isLayer(widget.name)) return null;
    return {
        name: widget.name,
        anchor: () => {
            if (!app.canvas.graph.nodes.includes(node) || node.flags?.collapsed) return null;
            const origin = app.canvas.canvas.getBoundingClientRect();
            const { scale, offset } = app.canvas.ds;
            const left = origin.left + (node.pos[0] + offset[0]) * scale;
            const right = left + node.size[0] * scale;
            const top = origin.top + (node.pos[1] + widget.last_y + offset[1]) * scale;
            return { row: { left, right, top, height: height * scale }, node: { left, right } };
        },
    };
}

function createPanel() {
    const element = document.createElement("div");
    element.className = "anima-merge-help";
    element.style.cssText = [
        "position:fixed",
        "z-index:10000",
        "pointer-events:none",
        "box-sizing:border-box",
        "width:260px",
        "padding:10px 12px",
        "border-radius:8px",
        "border:1px solid var(--border-color, #555)",
        "background:var(--comfy-menu-bg, #262729)",
        "color:var(--input-text, #ddd)",
        "box-shadow:0 4px 14px rgba(0,0,0,.35)",
        "font:13px/1.5 sans-serif",
    ].join(";");
    for (const style of ["font-weight:600", "margin-top:2px", "margin-top:6px;font-size:11px;opacity:.65"]) {
        const line = document.createElement("div");
        line.style.cssText = style;
        element.append(line);
    }
    document.body.append(element);
    return element;
}

function place() {
    const at = current?.anchor();
    if (!at) return hide();
    const { offsetWidth: width, offsetHeight: height } = panel;
    let left = at.node.right + GAP;
    let top = at.row.top + at.row.height / 2 - height / 2;
    if (left + width > window.innerWidth - MARGIN) left = at.node.left - GAP - width;
    if (left < MARGIN) {
        // no room on either side: above the slider, or below it at the top of the window
        left = Math.min(Math.max(at.row.left, MARGIN), window.innerWidth - width - MARGIN);
        top = at.row.top - height - GAP;
        if (top < MARGIN) top = at.row.top + at.row.height + GAP;
    }
    panel.style.left = `${left}px`;
    panel.style.top = `${Math.min(Math.max(top, MARGIN), window.innerHeight - height - MARGIN)}px`;
}

function follow() {
    place(); // the canvas can be panned or zoomed while the panel is open
    if (current) frame = requestAnimationFrame(follow);
}

function hide() {
    current = null;
    cancelAnimationFrame(frame);
    if (panel) panel.style.display = "none";
}

function show(target) {
    if (!target) return hide();
    const changed = !current || current.name !== target.name;
    current = target;
    panel ??= createPanel();
    if (changed || panel.style.display === "none") {
        const help = texts[language()];
        const [title, body, note] = panel.children;
        title.textContent = target.name;
        body.textContent = help.layers[target.name];
        note.textContent = help.note;
        panel.style.display = "block";
    }
    cancelAnimationFrame(frame);
    follow();
}

function update(event) {
    if (!texts || !(event.target instanceof Element)) return;
    if (current && event.target.closest(DIALOG)) return; // typing a value
    show(domTarget(event.target) ?? canvasTarget(event));
}

app.registerExtension({
    name: "anima_merge.layer_help",
    async setup() {
        const response = await fetch(new URL("./layer_help.json", import.meta.url));
        if (!response.ok) return;
        texts = await response.json();
        const listen = (type, handler) => window.addEventListener(type, handler, true);
        listen("pointermove", (event) => {
            if (!dragging) update(event);
        });
        listen("pointerdown", (event) => {
            update(event);
            dragging = current !== null;
        });
        for (const type of ["pointerup", "pointercancel"]) {
            listen(type, (event) => {
                dragging = false;
                update(event);
            });
        }
        document.documentElement.addEventListener("pointerleave", () => {
            if (!dragging) hide();
        });
        window.addEventListener("blur", () => {
            dragging = false;
            hide();
        });
    },
});

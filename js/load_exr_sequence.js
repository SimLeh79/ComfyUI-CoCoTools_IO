// Auto frame range button for CoCo Load EXR Sequence.
//
// One button, one route. Clicking it asks the server what frames the typed
// pattern actually has on disk and copies the range into start_frame and
// end_frame. Nothing here runs on its own: no widget is ever written without
// a click, and a failed scan writes nothing at all.
//
// This file is loaded on its own. ComfyUI globs extensions/**/*.js and the
// frontend imports each file separately, so nothing needs adding to index.js
// -- and adding it there would only mean sharing that file's fate.

import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

const NODE_NAME = "LoadExrSequence";
const BUTTON_LABEL = "Auto frame range";
const ROUTE = "/cocotools/frame_range";

// Only the newest click may write. Two clicks in a row on a cold network share
// can come back out of order, and the stale answer would quietly overwrite the
// fresh one.
let scanCounter = 0;

function report(severity, detail) {
    // The console always gets it: a toast is gone in seconds, and the gap list
    // can run longer than a toast should carry.
    const line = `[CoCoTools] ${BUTTON_LABEL}: ${detail}`;
    if (severity === "error") {
        console.error(line);
    } else if (severity === "warn") {
        console.warn(line);
    } else {
        console.log(line);
    }

    // Guarded rather than assumed: an older frontend has no toast manager, and
    // the console line above is already the durable record.
    app.extensionManager?.toast?.add({
        severity,
        summary: BUTTON_LABEL,
        detail,
        life: severity === "success" ? 4000 : 8000,
    });
}

function widgetNamed(node, name) {
    // By name, never by index: the node's widget order is not ours to assume.
    return node.widgets?.find((w) => w.name === name);
}

function clampToWidget(widget, value) {
    const { min, max } = widget.options ?? {};
    let clamped = value;
    if (typeof min === "number") clamped = Math.max(min, clamped);
    if (typeof max === "number") clamped = Math.min(max, clamped);
    return clamped;
}

async function scan(node, button) {
    const pathWidget = widgetNamed(node, "sequence_path");
    const startWidget = widgetNamed(node, "start_frame");
    const endWidget = widgetNamed(node, "end_frame");

    if (!pathWidget || !startWidget || !endWidget) {
        report("error", "This node has no sequence_path, start_frame or end_frame widget.");
        return;
    }

    const token = ++scanCounter;
    button.label = "Scanning...";
    button.disabled = true;
    node.setDirtyCanvas(true, true);

    let data;
    try {
        const response = await api.fetchApi(ROUTE, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ sequence_path: pathWidget.value }),
        });
        data = await response.json();
    } catch (error) {
        data = { ok: false, message: `Could not reach the server: ${error}` };
    }

    if (token !== scanCounter) {
        // A newer click is already in flight; it owns the button and the reset.
        return;
    }
    button.disabled = false;

    if (!data || !data.ok) {
        button.label = BUTTON_LABEL;
        node.setDirtyCanvas(true, true);
        report("error", (data && data.message) || "The scan returned nothing.");
        return;
    }

    // The server reports what is on disk; the widgets decide what they can
    // hold. Reading min/max off the widgets keeps their bounds in one place.
    const first = clampToWidget(startWidget, data.first);
    const last = clampToWidget(endWidget, data.last);

    startWidget.value = first;
    startWidget.callback?.(first);
    endWidget.value = last;
    endWidget.callback?.(last);

    // frame_step is deliberately left alone: a step of 2 on a complete
    // sequence is a legitimate choice, and the button does not get to undo it.
    // A regular step, when there is one, is mentioned in the message instead.

    button.label = `${BUTTON_LABEL} — ${first}-${last}`;
    node.setDirtyCanvas(true, true);

    let detail = data.message;
    if (first !== data.first || last !== data.last) {
        detail += `, clamped to ${first}-${last} by the widget range`;
    }
    if (data.gaps && data.gaps.length) {
        console.warn(`[CoCoTools] ${BUTTON_LABEL}: missing frames`, data.gaps);
    }
    report(data.gaps && data.gaps.length ? "warn" : "success", detail);
}

app.registerExtension({
    name: "CocoTools.LoadExrSequence",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_NAME) {
            return;
        }

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = onNodeCreated?.apply(this, arguments);
            const node = this;

            // Appended, never spliced. saver.js splices its format widgets in
            // at an index, which is why two dynamic groups there would shift
            // each other apart; appending leaves sequence_path .. normalize on
            // indices 0-4, so a workflow saved before this button still loads
            // its five values. serialize:false keeps the button out of
            // widgets_values on the way back out.
            const button = node.addWidget(
                "button",
                BUTTON_LABEL,
                null,
                () => { scan(node, button); },
                { serialize: false },
            );

            return result;
        };
    },
});

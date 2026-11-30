import { app } from "../../scripts/app.js";

app.registerExtension({
  name: "anima.afm.entropyPresets",
  beforeConfigureGraph(graph) {
    for (const node of graph.nodes ?? []) {
      if (node.type !== "AnimaAFMModelPatch") continue;
      const values = node.widgets_values;
      // The original full widget layout starts with mode and has the gate at index 8.
      if (!Array.isArray(values) || typeof values[0] !== "string" ||
          typeof values[8] !== "boolean") continue;
      // Connected parameter sockets carry positional link indices. Keep their original node.
      if (node.inputs?.some(input => input.name !== "model" && input.link != null)) continue;

      const [gate, beta, gamma] = values.slice(8, 11);
      if (typeof beta !== "number" || typeof gamma !== "number") continue;
      let preset = "off";
      if (gate) {
        if (beta === 0.1 && gamma === 4) preset = "2B";
        else if (beta === 2 && gamma === 0) preset = "2.9B";
        else continue; // Preserve arbitrary coefficients on the original node.
      }
      values.splice(8, 3, preset);
      if (node.inputs) {
        // Recent editors serialize unconnected widgets as sockets as well as widget values.
        node.inputs = node.inputs.filter(input => input.name !== "beta" && input.name !== "gamma");
        const slot = node.inputs.find(input => input.name === "entropy_gate");
        if (slot) {
          slot.name = "entropy_preset";
          slot.type = "COMBO";
          if (slot.widget) slot.widget.name = slot.name;
        }
      }
      node.type = "AnimaAFMModelPatchPresets";
      if (node.properties?.["Node name for S&R"] === "AnimaAFMModelPatch") {
        node.properties["Node name for S&R"] = node.type;
      }
    }
  },
});

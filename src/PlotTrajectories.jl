"""
PlotTrajectories.jl
-------------------
Run AFTER MPCFullUpdated has written mpc_qi_multiagent_results.json.

Usage:
    julia PlotTrajectories.jl                   # reads mpc_qi_multiagent_results.json
    julia PlotTrajectories.jl my_results.json   # custom path

Generates: trajectory_plots.html
  - 10 individual plots (position + velocity for each of the 5 agents)
  - Light/white IEEE-style theme
  - Reference line drawn as a step function that shifts at reassignment instants
  - Reassignment vertical marker with label on every affected plot
"""

using JSON

# ── helpers ────────────────────────────────────────────────────────────────────
js_array(v) = "[" * join(string.(v), ", ") * "]"
js_vec(v)   = "[" * join(v, ",\n") * "]"

# ── load data ──────────────────────────────────────────────────────────────────
json_path = length(ARGS) >= 1 ? ARGS[1] : "mpc_qi_multiagent_results.json"
isfile(json_path) || error("Results file not found: $json_path\nRun the MPC simulation first.")

data         = JSON.parsefile(json_path)
num_agents   = Int(data["num_agents"])
terminals    = data["terminals"]       # list of [p, v]  (1-based)
traj_t       = data["traj_t"]         # list(agent) -> list(block index)
traj_x1      = data["traj_x1"]        # list(agent) -> list(float)  position
traj_x2      = data["traj_x2"]        # list(agent) -> list(float)  velocity
ref_segs     = data["ref_segments"]   # list(agent) -> list([b_start, b_end, goal_idx])
reassign_ev  = get(data, "reassignment_events", [])
nu           = Int(get(data, "nu", 1))
total_blocks = if haskey(data, "total_blocks")
    Int(data["total_blocks"])
elseif haskey(data, "total_micro_steps")
    Int(ceil(Int(data["total_micro_steps"]) / nu))
else
    maximum(maximum.(traj_t))
end

# ── colour palette — print-friendly, distinguishable on white ─────────────────
COLOURS = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd",
           "#8c564b", "#e377c2", "#17becf"]
col(i) = COLOURS[mod1(i, length(COLOURS))]

# helper: block-time of a reassignment event (handles both JSON versions)
ev_block_t(ev) = haskey(ev, "block_t")    ? Int(ev["block_t"]) :
                 haskey(ev, "micro_step") ? Int(round(Int(ev["micro_step"]) / nu)) : 0

n_ra  = length(reassign_ev)
badge = n_ra == 0 ?
    "<span class='badge ok'>0 reassignments</span>" :
    "<span class='badge warn'>$(n_ra) reassignment(s)</span>"

# ── build traces for ONE agent, ONE state dimension ───────────────────────────
function agent_plot_traces(i::Int, state_dim::Int)
    c      = col(i)
    t_vec  = traj_t[i]
    s_vec  = state_dim == 1 ? traj_x1[i] : traj_x2[i]
    segs   = ref_segs[i]
    lbl    = state_dim == 1 ? "x1" : "x2"
    out    = String[]

    # 1. actual trajectory
    push!(out, """{
      type:'scatter', mode:'lines+markers',
      x:$(js_array(t_vec)), y:$(js_array(s_vec)),
      name:'Trajectory',
      line:{color:'$(c)', width:2},
      marker:{color:'$(c)', size:3, opacity:0.5},
      hovertemplate:'block=%{x}<br>$(lbl)=%{y:.5f}<extra></extra>'
    }""")

    # 2. reference as STEP FUNCTION
    # For each segment draw a horizontal line at the goal value.
    # Segments are separated by NaN so Plotly lifts the pen — no diagonal connectors.
    ref_x = String[]
    ref_y = String[]
    for (s_idx, seg) in enumerate(segs)
        t0   = Int(seg[1])
        t1   = Int(seg[2])
        g    = Int(seg[3])
        gval = state_dim == 1 ? Float64(terminals[g][1]) : Float64(terminals[g][2])
        push!(ref_x, string(t0), string(t1))
        push!(ref_y, string(gval), string(gval))
        if s_idx < length(segs)
            push!(ref_x, "null")
            push!(ref_y, "null")
        end
    end
    ref_x_js = "[" * join(ref_x, ", ") * "]"
    ref_y_js = "[" * join(ref_y, ", ") * "]"

    push!(out, """{
      type:'scatter', mode:'lines',
      x:$(ref_x_js), y:$(ref_y_js),
      name:'Goal reference',
      line:{color:'$(c)', width:1.8, dash:'dash'},
      connectgaps:false,
      hovertemplate:'ref=%{y:.4f}<extra></extra>'
    }""")

    # 3. initial state marker
    push!(out, """{
      type:'scatter', mode:'markers',
      x:[$(t_vec[1])], y:[$(s_vec[1])],
      name:'Initial',
      marker:{symbol:'circle-open', color:'$(c)', size:10,
              line:{color:'$(c)', width:2.5}},
      hovertemplate:'Initial $(lbl)=$(s_vec[1])<extra></extra>'
    }""")

    # 4. final state marker
    push!(out, """{
      type:'scatter', mode:'markers',
      x:[$(t_vec[end])], y:[$(s_vec[end])],
      name:'Final',
      marker:{symbol:'star', color:'$(c)', size:12,
              line:{color:'$(c)', width:1}},
      hovertemplate:'Final $(lbl)=$(s_vec[end])<extra></extra>'
    }""")

    return js_vec(out)
end

# ── shapes + annotations for reassignment verticals (agent-specific) ──────────
function agent_reassign_shapes(i::Int)
    evs = filter(ev -> Int(ev["agent"]) == i, reassign_ev)
    isempty(evs) && return "[]"
    js_vec(["{ type:'line', xref:'x', yref:'paper',
       x0:$(ev_block_t(ev)), x1:$(ev_block_t(ev)),
       y0:0, y1:1,
       line:{color:'#666666', width:1.2, dash:'dot'} }"
     for ev in evs])
end

function agent_reassign_annotations(i::Int)
    evs = filter(ev -> Int(ev["agent"]) == i, reassign_ev)
    isempty(evs) && return "[]"
    js_vec(["{ xref:'x', yref:'paper',
       x:$(ev_block_t(ev)), y:0.96,
       text:'Goal $(Int(ev["from_goal"]))→$(Int(ev["to_goal"]))',
       showarrow:true, arrowhead:2, arrowsize:0.8,
       arrowcolor:'#444',
       font:{size:10, color:'#333', family:'Arial'},
       bgcolor:'rgba(255,255,255,0.88)',
       bordercolor:'#bbb', borderwidth:1,
       ax:22, ay:-26 }"
     for ev in evs])
end

# ── per-plot layout (white, IEEE-style) ───────────────────────────────────────
function plot_layout(title_text::String, ylabel::String,
                     shapes_js::String, annot_js::String)
    """{
    title:{text:'$(title_text)', font:{size:12, color:'#111', family:'Arial'},
           x:0.5, xanchor:'center', pad:{b:4}},
    paper_bgcolor:'#ffffff',
    plot_bgcolor: '#ffffff',
    font:{family:'Arial, sans-serif', color:'#222', size:10},
    xaxis:{
      title:{text:'Block index  (z-system time)', font:{size:10}, standoff:8},
      gridcolor:'#e0e0e0', gridwidth:1,
      zerolinecolor:'#aaaaaa', zerolinewidth:1,
      linecolor:'#aaaaaa', linewidth:1,
      mirror:true, showline:true,
      ticks:'outside', tickcolor:'#aaa', tickfont:{size:9}
    },
    yaxis:{
      title:{text:'$(ylabel)', font:{size:10}, standoff:8},
      gridcolor:'#e0e0e0', gridwidth:1,
      zerolinecolor:'#aaaaaa', zerolinewidth:1,
      linecolor:'#aaaaaa', linewidth:1,
      mirror:true, showline:true,
      ticks:'outside', tickcolor:'#aaa', tickfont:{size:9}
    },
    legend:{
      bgcolor:'rgba(255,255,255,0.95)',
      bordercolor:'#ccc', borderwidth:1,
      font:{size:9, family:'Arial'},
      orientation:'h', x:0.0, y:-0.28,
      traceorder:'normal'
    },
    shapes:      $(shapes_js),
    annotations: $(annot_js),
    margin:{t:40, b:85, l:55, r:15},
    hovermode:'x unified'
  }"""
end

# ── build all 10 plot divs + JS calls ─────────────────────────────────────────
plot_divs = String[]
plot_js   = String[]

for i in 1:num_agents
    for (sd, ylabel, slabel) in [(1, "x₁  (position)", "Position"),
                                  (2, "x₂  (velocity)", "Velocity")]
        pid    = "plot_ag$(i)_$(sd == 1 ? "pos" : "vel")"
        title  = "Agent $(i) — $(slabel)"
        traces = agent_plot_traces(i, sd)
        shapes = agent_reassign_shapes(i)
        anns   = agent_reassign_annotations(i)
        layout = plot_layout(title, ylabel, shapes, anns)

        push!(plot_divs, """  <div class="plot-wrap">
    <div id="$(pid)" class="plot-box"></div>
  </div>""")

        push!(plot_js, "  Plotly.newPlot('$(pid)', $(traces), $(layout), {responsive:true, displayModeBar:false});")
    end
end

plot_divs_html = join(plot_divs, "\n")
plot_js_str    = join(plot_js,   "\n")

# ── reassignment summary table ────────────────────────────────────────────────
function reassign_table_html()
    isempty(reassign_ev) &&
        return "<p class='ok-msg'>No reassignments occurred during this simulation.</p>"
    rows = join(["""  <tr>
    <td>$(Int(ev["agent"]))</td>
    <td>$(Int(ev["from_goal"]))</td>
    <td>$(Int(ev["to_goal"]))</td>
    <td>$(ev_block_t(ev))</td>
    <td>$(Int(ev["block_iter"]))</td>
    <td>$(round(Float64(ev["state_x1"]); digits=5))</td>
    <td>$(round(Float64(ev["state_x2"]); digits=5))</td>
  </tr>""" for ev in reassign_ev], "\n")
    return """<table>
  <thead><tr>
    <th>Agent</th><th>From Goal</th><th>To Goal</th>
    <th>Block (z-time)</th><th>Block iter</th>
    <th>x₁ at event</th><th>x₂ at event</th>
  </tr></thead>
  <tbody>
$(rows)
  </tbody>
</table>"""
end

goal_rows = join(["  <tr><td>$(g)</td><td>$(round(Float64(terminals[g][1]);digits=4))</td><td>$(round(Float64(terminals[g][2]);digits=4))</td></tr>"
                  for g in 1:length(terminals)], "\n")

# ══════════════════════════════════════════════════════════════════════════════
# HTML
# ══════════════════════════════════════════════════════════════════════════════
html = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>QI-MPC Trajectory Report</title>
<script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
<style>
* { box-sizing: border-box; margin: 0; padding: 0; }
body {
  font-family: Arial, sans-serif;
  background: #f0f0f0;
  color: #222;
  padding: 28px 36px;
}
h1 {
  font-size: 1.3em;
  font-weight: 700;
  color: #111;
  border-bottom: 2px solid #bbb;
  padding-bottom: 8px;
  margin-bottom: 14px;
}
h2 {
  font-size: 1.0em;
  font-weight: 700;
  color: #111;
  margin: 26px 0 10px;
  padding-left: 9px;
  border-left: 3px solid #1f77b4;
}
.meta {
  font-size: 12px;
  color: #555;
  margin-bottom: 20px;
  line-height: 2.0;
}
.meta strong { color: #111; }
.badge {
  display: inline-block;
  padding: 2px 9px;
  border-radius: 3px;
  font-size: 11.5px;
  font-weight: 700;
  margin-left: 8px;
  vertical-align: middle;
}
.badge.ok   { background: #e8f5e9; color: #2e7d32; border: 1px solid #a5d6a7; }
.badge.warn { background: #fff3e0; color: #bf360c; border: 1px solid #ffcc80; }
.legend-note {
  font-size: 11px;
  color: #666;
  margin-bottom: 16px;
}
/* 2-column grid: col1 = position plots, col2 = velocity plots */
.plots-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 16px;
  margin-bottom: 30px;
}
.plot-wrap {
  background: #ffffff;
  border: 1px solid #ccc;
  border-radius: 3px;
  padding: 8px 8px 4px 8px;
}
.plot-box { height: 290px; }
table {
  border-collapse: collapse;
  width: 100%;
  font-size: 12px;
  background: #fff;
  margin-top: 6px;
  margin-bottom: 20px;
}
th, td { border: 1px solid #ccc; padding: 6px 11px; text-align: center; }
th { background: #f0f4f8; color: #222; font-weight: 600; }
tr:nth-child(even) td { background: #f9f9f9; }
.ok-msg { color: #2e7d32; font-size: 12.5px; margin-top: 4px; }
</style>
</head>
<body>

<h1>QI-Driven MPC — Multi-Agent Trajectory Report $(badge)</h1>

<div class="meta">
  <strong>Total blocks (z-steps):</strong> $(total_blocks) &nbsp;&nbsp;
  <strong>Micro-steps per block (ν):</strong> $(nu) &nbsp;&nbsp;
  <strong>Agents:</strong> $(num_agents) &nbsp;&nbsp;
  <strong>Goals:</strong> $(length(terminals)) &nbsp;&nbsp;
  <strong>Reassignments:</strong> $(n_ra)<br>
  Solid line = z-system state trajectory &nbsp;|&nbsp;
  Dashed line = assigned goal reference (steps to new level on reassignment) &nbsp;|&nbsp;
  Dotted vertical = reassignment instant &nbsp;|&nbsp;
  ○ = initial state &nbsp;&nbsp; ★ = final state
</div>

<h2>Trajectory Plots — Position x₁ (left column) and Velocity x₂ (right column)</h2>
<p class="legend-note">
  Each row corresponds to one agent. The dashed reference line shows the
  currently assigned goal target. When a reassignment occurs, the reference
  steps to the new goal value; the dotted vertical line marks the exact block
  at which the switch happened.
</p>

<div class="plots-grid">
$(plot_divs_html)
</div>

<h2>Reassignment Events</h2>
$(reassign_table_html())

<h2>Goal Targets</h2>
<table style="width:280px">
  <thead><tr><th>Goal</th><th>Target x₁</th><th>Target x₂</th></tr></thead>
  <tbody>
$(goal_rows)
  </tbody>
</table>

<script>
$(plot_js_str)
</script>
</body>
</html>
"""

out_path = "trajectory_plots.html"
open(out_path, "w") do f; write(f, html); end
println("HTML plot written to: $(out_path)")

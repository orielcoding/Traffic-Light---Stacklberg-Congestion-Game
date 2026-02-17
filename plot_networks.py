"""Plot the graph structure of each network (nodes and edges only)."""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import networkx as nx

from networks import get_network


# Hand-picked layouts for readability
LAYOUTS = {
    'pigou': {'s': (0, 0), 't': (2, 0)},
    'braess': {'s': (0, 1), 'v': (1, 2), 'w': (1, 0), 't': (2, 1)},
}


def plot_network(name):
    net = get_network(name)
    edges = net['edges']
    junctions = net['junctions']

    G = nx.MultiDiGraph()
    G.add_nodes_from(net['nodes'])
    for i, (u, v) in enumerate(edges):
        G.add_edge(u, v, label=f'e{i}')

    pos = LAYOUTS.get(name)
    if pos is None:
        pos = nx.spring_layout(G, seed=42)

    fig, ax = plt.subplots(figsize=(5, 4))

    # Color junction nodes differently
    node_colors = ['#ff7f7f' if n in junctions else '#a0c4ff' for n in G.nodes()]

    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=700, node_color=node_colors,
                           edgecolors='black', linewidths=1.5)
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=14, font_weight='bold')

    # Draw edges with curved arrows for parallel edges
    edge_counts = {}
    for u, v, data in G.edges(data=True):
        key = (u, v)
        edge_counts[key] = edge_counts.get(key, 0) + 1
        rad = 0.2 * (edge_counts[key] - 1) if edge_counts[key] > 1 else 0.0
        ax.annotate('', xy=pos[v], xytext=pos[u],
                    arrowprops=dict(arrowstyle='->', color='black', lw=1.8,
                                   connectionstyle=f'arc3,rad={rad}'))
        # Edge label at midpoint
        mid_x = (pos[u][0] + pos[v][0]) / 2 + rad * 0.3
        mid_y = (pos[u][1] + pos[v][1]) / 2 + rad * 0.5
        ax.text(mid_x, mid_y, data['label'], fontsize=9, ha='center', va='center',
                bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='gray', alpha=0.8))

    junction_str = ', '.join(junctions.keys()) if junctions else 'none'
    ax.set_title(f'{name} network\njunctions (red): {junction_str}', fontsize=12)
    ax.set_axis_off()
    fig.tight_layout()

    filename = f'{name}_graph.pdf'
    fig.savefig(filename)
    plt.close(fig)
    print(f'Saved {filename}')


if __name__ == '__main__':
    for name in ['pigou', 'braess']:
        plot_network(name)

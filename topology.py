import networkx as nx
import matplotlib.pyplot as plt
import random


def create_random_graph(n, p, graph_name=None):

    G = nx.erdos_renyi_graph(n, p)

    if graph_name != None:

        nx.draw(G, with_labels=True)
        plt.savefig(graph_name)
    return G


def create_random_ring_graph(n, graph_name=None):

    nodes = list(range(n))
    

    random.shuffle(nodes)
    

    G = nx.Graph()
    

    G.add_nodes_from(range(n))


    for i in range(n):
        G.add_edge(nodes[i], nodes[(i+1) % n])
    return G


def create_regular_graph(n, d, graph_name=None):

    G = nx.random_regular_graph(d, n)
    
    if graph_name != None:

        nx.draw(G, with_labels=True)
        plt.savefig(graph_name)
    return G
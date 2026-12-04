import numpy as np
import sys
import networkx as nx
from .io import RidgeSegmentCatalog3D
from collections import defaultdict
from sklearn.cluster import DBSCAN
from scipy.spatial import KDTree
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.sparse import coo_matrix

def build_mst(points, k=10):
    """Constructs a Minimum Spanning Tree (MST) from given points."""
    tree = KDTree(points)
    distances, indices = tree.query(points, k=k + 1)

    row, col, data = [], [], []
    for i in range(len(points)):
        for j in range(1, k + 1):
            row.append(i)
            col.append(indices[i, j])
            data.append(distances[i, j])

    sparse_dist_matrix = coo_matrix((data, (row, col)), )
    mst_sparse = minimum_spanning_tree(sparse_dist_matrix).tocoo()

    G = nx.Graph()
    for i, j, weight in zip(mst_sparse.row, mst_sparse.col, mst_sparse.data):
        G.add_edge(int(i), int(j), weight=weight)

    return G

def detect_branch_points(mst):
    """Find nodes with degree > 2 (branch points)."""
    return [node for node, degree in dict(mst.degree()).items() if degree > 2]

def split_mst_at_branches(mst, branch_points):
    """Splits the MST into ordered paths after removing branch points.

    Since branch points are removed, each remaining connected component is a
    simple path (max degree 2).  The nodes in each component are returned in
    traversal order starting from one of the path endpoints.
    """
    G = mst.copy()
    G.remove_nodes_from(branch_points)

    ordered_segments = []
    for component in nx.connected_components(G):
        subgraph = G.subgraph(component)
        # Endpoints have degree <= 1; start traversal from one of them so the
        # result is a properly ordered path rather than an arbitrary DFS tree.
        endpoints = [n for n in subgraph.nodes() if subgraph.degree(n) <= 1]
        start = endpoints[0] if endpoints else next(iter(component))
        path = list(nx.dfs_preorder_nodes(subgraph, source=start))
        ordered_segments.append(path)

    return ordered_segments

def segment_filaments_with_dbscan(points, filament_segments, eps=0.02, min_samples=5):
    """Clusters MST segments using DBSCAN, returning ordered index arrays.

    Each entry in the returned list is an ordered NumPy array of point indices
    belonging to one filament, in the path order established by the MST.
    DBSCAN is used only for noise removal; noise points (label -1) are dropped.
    If a segment contains multiple DBSCAN clusters they are each returned as
    a separate ordered array.
    """
    filaments = []

    for segment in filament_segments:
        segment_points = np.array([points[idx] for idx in segment])
        dbscan = DBSCAN(eps=eps, min_samples=min_samples)
        segment_labels = dbscan.fit_predict(segment_points)

        # Collect indices per cluster label, preserving MST traversal order.
        clusters = defaultdict(list)
        for idx, lbl in zip(segment, segment_labels):
            if lbl != -1:
                clusters[lbl].append(idx)
        filaments.extend(np.asarray(cluster, dtype=np.int32) for cluster in clusters.values())

    return filaments

def interpolate_segments(ridge_segments: RidgeSegmentCatalog3D, n_points: int=100, comm=None, output_name=None) -> RidgeSegmentCatalog3D:

    """Interpolate 3D filament segments.

    The input catalogue is expected to contain x, y and z coordinates.
    Each filament is interpolated independently using a cubic spline
    parameterised by cumulative 3D distance along the filament.

    Parameters
    ----------
    ridge_segments : RidgeSegmentCatalog
        Input catalogue containing x, y, z coordinates.
    n_points : int
        Number of interpolated points per filament.
    comm : MPI communicator, optional
        MPI communicator for parallel processing.
    output_name : str, optional
        Output catalogue filename.

    Returns
    -------
    RidgeSegmentCatalog or None
        Interpolated catalogue on rank 0, otherwise None.
    """
    from scipy.interpolate import CubicSpline

    n_filaments = ridge_segments.metadata["n_filaments"]

    x_out = np.zeros(n_points * n_filaments)
    y_out = np.zeros(n_points * n_filaments)
    z_out = np.zeros(n_points * n_filaments)
    ridge_id_out = np.zeros(
        n_points * n_filaments,
        dtype=int
    )

    rank = comm.rank if comm is not None else 0
    size = comm.size if comm is not None else 1

    i_done = 0

    for filament_index, filament_x, filament_y, filament_z in (
        ridge_segments.iterate_ridges()
    ):
        if filament_index % size != rank:
            continue

        if rank == 0:
            if i_done % 100 == 0:
                print(
                    f"Rank 0 done {i_done} of about "
                    f"{n_filaments // size} filaments"
                )
            i_done += 1

        # Convert to numpy arrays.
        filament_x = np.asarray(filament_x, dtype=float)
        filament_y = np.asarray(filament_y, dtype=float)
        filament_z = np.asarray(filament_z, dtype=float)

        # Need at least two points to interpolate.
        if len(filament_x) < 2:
            continue

        # Construct 3D coordinates.
        points = np.column_stack(
            (filament_x, filament_y, filament_z)
        )

        # Calculate cumulative 3D distance along the filament.
        differences = np.diff(points, axis=0)

        distances = np.linalg.norm(
            differences,
            axis=1
        )

        cumulative_distance = np.concatenate(
            ([0.0], np.cumsum(distances))
        )

        # Remove duplicate points. CubicSpline requires strictly
        # increasing x values.
        unique_mask = np.concatenate(
            (
                [True],
                np.diff(cumulative_distance) > 0
            )
        )

        cumulative_distance = cumulative_distance[unique_mask]
        points = points[unique_mask]

        if len(points) < 2:
            continue

        # Normalise path length to [0, 1].
        t = cumulative_distance / cumulative_distance[-1]

        t_new = np.linspace(
            0.01,
            0.99,
            n_points
        )

        # Independently interpolate x, y and z as a function of
        # distance along the filament.
        x_spline = CubicSpline(t, points[:, 0])
        y_spline = CubicSpline(t, points[:, 1])
        z_spline = CubicSpline(t, points[:, 2])

        x_spline_out = x_spline(t_new)
        y_spline_out = y_spline(t_new)
        z_spline_out = z_spline(t_new)

        slc = slice(
            filament_index * n_points,
            (filament_index + 1) * n_points
        )

        x_out[slc] = x_spline_out
        y_out[slc] = y_spline_out
        z_out[slc] = z_spline_out
        ridge_id_out[slc] = filament_index

    # Combine the MPI results.
    if comm is not None:
        x_out = comm.reduce(x_out)
        y_out = comm.reduce(y_out)
        z_out = comm.reduce(z_out)
        ridge_id_out = comm.reduce(ridge_id_out)

    if rank == 0:
        output_name = (
            ridge_segments.filename
            if output_name is None
            else output_name
        )

        output = RidgeSegmentCatalog3D(output_name)

        output.metadata["n_filaments"] = n_filaments

        output.set_column("x", x_out)
        output.set_column("y", y_out)
        output.set_column("z", z_out)
        output.set_column("ridge_id", ridge_id_out)

    else:
        output = None

    return output

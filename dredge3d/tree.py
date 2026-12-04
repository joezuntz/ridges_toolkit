from .utils import haversine_distance
import numpy as np
import numba
from scipy.spatial import KDTree

def make_tree(coordinates):

    print("Building tree from coordinates")
    tree = KDTree(coordinates)
    return tree


def query_tree(tree, points, radius):
    """
    Query a HealpixTree to find the points within
    a specified radius of the input points.

    Parameters:
    -----------
    tree : kdtree
        The object used for querying nearest neighbors.

    points : array-like
        An array of points for which the nearest neighbors
        are to be found. Each point should have the same dimensionality
        as the KD Tree. Shape (npoint, ndim)

    radius : float
        The radius within which to find neighbors for each point.
        In radians.

    Returns:
    --------
    packed_indices : numpy.ndarray
        An array of indices of the nearest neighbors for each input point.
        The shape is (npoint, max_count). Only the start of each array is
        valid.

    counts : numpy.ndarry
        The number of valid indices for each point.

    packed_distances : numpy.ndarray
        An array of distances to the nearest neighbors for
        each input point. Also of shape (npoint, max_count)
    """
    output = tree.query_ball_point(points, radius)
    npoint = len(points)
    counts = np.array([len(idx) for idx in output], dtype=np.int64)

    max_output = counts.max(initial=0)
    packed_indices = np.zeros((npoint, max_output), dtype=np.int64)
    packed_distances = np.zeros((npoint, max_output), dtype=np.float64)

    for i, indices in enumerate(output):
        packed_indices[i, :len(indices)] = indices
        packed_distances[i, :len(indices)] = np.linalg.norm(tree.data[indices] - points[i], axis=1)

    return packed_indices, counts, packed_distances

def cut_points_with_tree(ridges, tree, bandwidth, threshold=4):
    """
    Remove ridge points that have no data point within
    `threshold * bandwidth`.
    """
    radius = threshold * bandwidth
    neighbors = tree.query_ball_point(ridges, radius)
    keep = np.fromiter((len(n) > 0 for n in neighbors), dtype=bool)
    return ridges[keep]

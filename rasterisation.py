import numpy as np


def clip(subjectPolygon, clipPolygon):
    '''
    Sutherland Hodgman polygon clipping
    sourced from:
    https://rosettacode.org/wiki/Sutherland-Hodgman_polygon_clipping
    clipPolygon must be counterclockwise
    '''
    def inside(p):
        return (cp2[0]-cp1[0])*(p[1]-cp1[1]) >= (cp2[1]-cp1[1])*(p[0]-cp1[0])

    def computeIntersection():
        dc = [cp1[0] - cp2[0], cp1[1] - cp2[1]]
        dp = [s[0] - e[0], s[1] - e[1]]
        n1 = cp1[0] * cp2[1] - cp1[1] * cp2[0]
        n2 = s[0] * e[1] - s[1] * e[0]
        n3 = 1.0 / (dc[0] * dp[1] - dc[1] * dp[0])
        return [(n1*dp[0] - n2*dc[0]) * n3, (n1*dp[1] - n2*dc[1]) * n3]

    outputList = subjectPolygon
    cp1 = clipPolygon[-1]

    for clipVertex in clipPolygon:
        cp2 = clipVertex
        inputList = outputList
        outputList = []
        s = inputList[-1]

        for subjectVertex in inputList:
            e = subjectVertex
            if inside(e):
                if not inside(s):
                    outputList.append(computeIntersection())
                outputList.append(e)
            elif inside(s):
                outputList.append(computeIntersection())
            s = e
        cp1 = cp2
    return (outputList)


a_buffer_lookup = np.load("a_buffer_lookup_table.npy", allow_pickle=True)


def get_overlap(polygon, x, y):
    '''
    Caclulate the overlapping polygon for pixel x in current scanline y
    and returns the estimated overlap from the lookup table
    '''
    clipped_poly = np.array(
        clip(polygon, [[x, y], [x+1, y], [x+1, y+1], [x, y+1]]))
    # map clipped polygon to 8x8
    clipped_poly[:, 0] -= x
    clipped_poly[:, 1] -= y
    clipped_poly *= 8
    clipped_poly = np.round(clipped_poly).astype(int)
    # HACK remove points missed by the clipping implementation
    # these likely lie on y or y+1 and outside of bounds x or other way around
    clipped_poly = clipped_poly[~(
        (8 < clipped_poly).any(axis=1) ^
        (clipped_poly < 0).any(axis=1))]
    i0 = np.arange(clipped_poly.shape[0])
    i1 = np.roll(i0, -1)
    clipped_poly_edges = np.vstack((i0, i1)).T
    lookup_edges = clipped_poly[clipped_poly_edges].reshape(
        clipped_poly_edges.shape[0], 4).T
    overlaps = a_buffer_lookup[lookup_edges[0],
                               lookup_edges[1], lookup_edges[2], lookup_edges[3]]
    return np.uint64.bit_count(np.bitwise_xor.reduce(overlaps)) / 64


def raster_polygon(polygon, borders, debug):
    '''
    polygon: expected shape (n,2)
    borders: expected shape (n,2)
    '''
    # TODO asserts
    x_min, y_min = np.floor(polygon.min(axis=0)).astype(int)
    x_max, y_max = np.ceil(polygon.max(axis=0)).astype(int)
    x_indices = np.arange(x_min, x_max)
    img = np.zeros((y_max - y_min, x_max - x_min))

    edge_table_order = polygon[borders, 1].argsort()
    edge_table = np.take_along_axis(borders, edge_table_order, 1)
    # edges[x_start,y_start,x_end,y_end,m_inverse]
    edges = np.hstack((
        polygon[edge_table].reshape(len(polygon), 4),
        np.zeros((len(polygon), 1))
    ))
    d_y = edges[:, 3] - edges[:, 1]
    valid_d_y = d_y.nonzero()[0]
    # m_inverse
    edges[valid_d_y, 4] = (edges[valid_d_y, 2] -
                           edges[valid_d_y, 0]) / d_y[valid_d_y]

    active_edge_table = np.empty((0, 5))
    for y in range(y_min, y_max):
        # prep
        # find new active edges and append to active edge table
        new_active = (y <= edges[:, 1]) & (edges[:, 1] <= y + 1)
        active_edge_table = np.append(active_edge_table, np.vstack((
            edges[new_active, 2],  # x_end
            edges[new_active, 3],  # y_end
            edges[new_active, 0],  # x_start
            # calculate x for intersection with y
            edges[new_active, 0] - (edges[new_active, 1] %
                                    1) * edges[new_active, 4],  # x_start_next
            edges[new_active, 4],  # m_inverse
        )).T, axis=0)
        # update x values of next scanline
        # clip edge if y_end falls within current scanline!
        next_inactive_edges = active_edge_table[:, 1] < (y + 1)
        active_edge_table[next_inactive_edges,
                          3] = active_edge_table[next_inactive_edges, 0]
        active_edge_table[~next_inactive_edges,
                          3] += active_edge_table[~next_inactive_edges, 4]
        # handle current line
        edge_ranges = active_edge_table[:, [2, 3]]
        edge_ranges = np.take_along_axis(edge_ranges, edge_ranges.argsort(), 1)
        edge_ranges = np.vstack((
            np.floor(edge_ranges[:, 0]),
            np.ceil(edge_ranges[:, 1])
        )).T.astype(int)

        # determine special cases
        num_active_edges = active_edge_table.shape[0]
        pixel_cutting_edges = (
            (edge_ranges[:, 0].reshape(num_active_edges, 1) <= x_indices) &
            (x_indices < edge_ranges[:, 1].reshape(num_active_edges, 1)))
        edge_cases = pixel_cutting_edges.any(axis=0)
        # "color" the special cases
        img[y_min - y - 1,
            edge_cases] = [get_overlap(polygon, x, y) for x in x_indices[edge_cases]]

        # weights for normal pixels can be determined easily
        # just check whether they lie in between the outer edges of this row
        # simplification would not cover non-convex polygons
        normal_pixels = x_indices[~edge_cases]
        left_most_edge, right_most_edge = edge_ranges[:, 0].min(
        ), edge_ranges[:, 1].max()
        img[y_min - y - 1, normal_pixels - x_min] = (
            (left_most_edge <= normal_pixels) &
            (normal_pixels < right_most_edge)
        ).astype(float)

        # post
        # remove edges that have been fully scanned
        active_edge_table[:, 2] = active_edge_table[:, 3]
        active_edge_table = active_edge_table[~next_inactive_edges]

    return img

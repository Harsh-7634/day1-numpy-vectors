"""NumPy vector calculations: dot products, transformations and N-D arrays."""
import numpy as np


def dot_products():
    a = np.array([1, 2, 3])
    b = np.array([4, 5, 6])
    print("=== Dot and cross products ===")
    print("a =", a, " b =", b)
    print("a . b =", np.dot(a, b))
    print("a x b =", np.cross(a, b))
    cosine = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
    print("angle between a and b (degrees):", round(float(np.degrees(np.arccos(cosine))), 2))


def linear_transformations():
    point = np.array([1.0, 0.0])
    theta = np.radians(90)
    rotate = np.array([[np.cos(theta), -np.sin(theta)],
                       [np.sin(theta), np.cos(theta)]])
    scale = np.diag([2.0, 3.0])
    print("\n=== Linear transformations ===")
    print("point:", point)
    print("rotated 90 degrees:", np.round(rotate @ point, 2))
    print("rotated, then scaled:", np.round(scale @ rotate @ point, 2))

    m = np.array([[4.0, 2.0], [1.0, 3.0]])
    print("matrix:\n", m)
    print("determinant:", round(float(np.linalg.det(m)), 2))
    print("inverse:\n", np.linalg.inv(m))
    print("eigenvalues:", np.linalg.eigvals(m).real)
    print("solve m x = [10, 5]:", np.linalg.solve(m, np.array([10.0, 5.0])))


def multidimensional_arrays():
    cube = np.arange(24).reshape(2, 3, 4)
    print("\n=== Multi-dimensional arrays ===")
    print("shape:", cube.shape, " dimensions:", cube.ndim)
    print("sum over axis 0:\n", cube.sum(axis=0))
    print("mean of each block:", cube.mean(axis=(1, 2)))
    print("slice cube[1, :, 2]:", cube[1, :, 2])
    print("transposed shape:", cube.transpose(2, 0, 1).shape)
    print("broadcasting (first block + [0, 10, 20, 30]):\n", cube[0] + np.array([0, 10, 20, 30]))


if __name__ == "__main__":
    dot_products()
    linear_transformations()
    multidimensional_arrays()

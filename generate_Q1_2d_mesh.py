import numpy as np

def generate_Q1_2d_mesh(L, Nel):
    n = int(np.sqrt(Nel))#تعداد المانها در هر راستا
    x_spacing = np.linspace(0, L, n + 1)
    y_spacing = np.linspace(0, L, n + 1)
    xx, yy = np.meshgrid(x_spacing, y_spacing)
    yy = np.flipud(yy)  #مقادیر وای از پایین به بالا زیاد شه که تو پایتون دیفالت برعکس مثل متلب
    node_idx = np.arange(0, xx.size).reshape(xx.shape)#یک ماتریس شماره‌گذاری گره‌ها است که دقیقاً با شبکه‌ی مختصات  (ایکس ایکس و وای وای) هم‌راستاست
    elemental_node_idx = np.zeros((Nel, 4), dtype=int) #هر سطر مربوط به یک المان مربعی Q1 است.#هر ستون شماره‌ی یکی از ۴ گره‌ی آن المان را در خود دارد.
    kk = 0
    for j in range(n):
        for i in range(n):
            tmp_node_idx = node_idx[i:i+2, j:j+2]
            elemental_node_idx[kk, :] = [tmp_node_idx[0, 0], tmp_node_idx[1, 0], tmp_node_idx[1, 1], tmp_node_idx[0, 1]]
            kk += 1
    node_position = np.zeros((node_idx.size, 2))
    for i in range(node_position.shape[0]):
        node_position[i, 0] = xx.ravel()[i]
        node_position[i, 1] = yy.ravel()[i]
    boundary_node_idx = {
        'W': np.where(np.isclose(node_position[:,0], 0))[0],
        'E': np.where(np.isclose(node_position[:,0], L))[0],
        'S': np.where(np.isclose(node_position[:,1], 0))[0],
        'N': np.where(np.isclose(node_position[:,1], L))[0]
    }
    boundary_element_idx_W = []
    boundary_element_idx_E = []
    boundary_element_idx_S = []
    boundary_element_idx_N = []
    for i in range(Nel):
        elem_nodes = elemental_node_idx[i, :]
        if np.any(np.isin(elem_nodes, boundary_node_idx['W'])):
            boundary_element_idx_W.append(i)
        if np.any(np.isin(elem_nodes, boundary_node_idx['E'])):
            boundary_element_idx_E.append(i)
        if np.any(np.isin(elem_nodes, boundary_node_idx['S'])):
            boundary_element_idx_S.append(i)
        if np.any(np.isin(elem_nodes, boundary_node_idx['N'])):
            boundary_element_idx_N.append(i)
    boundary_element_idx = {
        'W': np.unique(boundary_element_idx_W),
        'E': np.unique(boundary_element_idx_E),
        'S': np.unique(boundary_element_idx_S),
        'N': np.unique(boundary_element_idx_N)
    }
    dofs_per_cell = 4
    return dofs_per_cell, node_position, elemental_node_idx, boundary_node_idx, boundary_element_idx
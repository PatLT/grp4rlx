"""
This code implements the method described in Ikeda et al (2021) to compute measures of distortion when certain BCC structures 
transform into omega structures during relaxation. The implementation is in python and pymatgen, and also includes a simple 
command line version.

The distortion happens due to the low temperature dynamicaly instability of these phases. In particular, this occurs for group 
IV elements (e.g. Ti, Zr). DFT relaxation captures this actual physical instability and typically distorts  these strucutres 
into the related hexagonal omega phase. Accurate MLIPs (should!) capture the same behaviour. 

Ikeda et al (2021) https://www.nature.com/articles/s41524-021-00502-y
"""

import numpy as np
from pymatgen.util.coord import pbc_shortest_vectors
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from scipy.spatial.transform import Rotation
from scipy.optimize import minimize

def unique_directions(uvw, ops):
    dirs = {tuple(int(round(x)) for x in op.rotation_matrix @ np.asarray(uvw)) for op in ops}
    return sorted({max(d, tuple(-x for x in d)) for d in dirs}, reverse=True)

def mirror_cart(uvw, lattice):
    """Cartesian mirror through the plane normal to [uvw] that creates a BCC twin structure."""
    n = lattice.get_cartesian_coords(uvw) # [uvw] is a real-space direction
    n /= np.linalg.norm(n)
    return np.eye(3) - 2 * np.outer(n, n), n * np.mean(lattice.abc) * np.sqrt(3)/4

class PairedStrucs():
    def __init__(self,struc_0_input,struc_1_ref) -> None:
        self.lattice_0 = struc_0_input.lattice
        self.frac_coords_0 = struc_0_input.frac_coords
        self.cart_coords_1 = struc_1_ref.cart_coords
        # Test that both structures have the same number of atom sites, otherwise the method will not work! 
        if len(self.frac_coords_0) != len(self.cart_coords_1):
            raise ValueError(f'Both structures must have same number of sites. Found {len(self.frac_coords_0)} and {len(self.cart_coords_1)}.')

        self.prim_vol_0 = struc_0_input.volume / struc_0_input.num_sites

        self.init_params = np.array([1.,0.,0.,0.,0.,0.,0.])

        # Define 111 plane mirror operations
        bcc_conv = SpacegroupAnalyzer(struc_1_ref).get_conventional_standard_structure()
        ops = SpacegroupAnalyzer(bcc_conv).get_point_group_operations()
        self.mirrors = {d: mirror_cart(d, bcc_conv.lattice) for d in unique_directions([1, 1, 1], ops)}
        self.twin_directions = list(self.mirrors.keys())

        # Use this attribute for actual operations
        self.cart_coords_1_twin = self.cart_coords_1.copy()
        self._twin_count = 0
        self._end_twin_count = 5
        self._current_struc = 0

    @property
    def ref_lattice_desc(self):
        if self._current_struc > 0:
            return 'BCC twin [' + ''.join(map(str,self.twin_directions[self._current_struc-1])) + ']'
        else:
            return 'BCC reference'

    def __iter__(self):
        return self

    def __next__(self):
        # Have original + 4 twin structures to iterate over
        if self._twin_count >= self._end_twin_count:
            self.cart_coords_1_twin = self.cart_coords_1.copy() # reset to original structure
            self._twin_count = 0
            self._current_struc = 0
            raise StopIteration

        # Get next twinned structure
        if self._twin_count > 0:
            self.cart_coords_1_twin = self.mirror_coords(self.cart_coords_1,*self.mirrors[self.twin_directions[self._twin_count-1]])
            self._current_struc = self._twin_count
        self._twin_count += 1

    def mirror_coords(self,cart_coords_1,reflection_matrix,translation):
        return (cart_coords_1 + translation) @ reflection_matrix.T

    def get_nearest_pairs(self,cart_coords_1,rtn_displacement_vecs=True):
        v,d2 = pbc_shortest_vectors(self.lattice_0,self.frac_coords_0,self.lattice_0.get_fractional_coords(cart_coords_1),return_d2=True)
        # Greedy search for best pairs
        d_min = d2.copy()
        n = len(cart_coords_1)
        d2_total = 0.0
        d_i_vecs = np.zeros((n,3))
        for i in range(n):
            pair_0,pair_1 = np.unravel_index(np.argmin(d_min),(n,n))
            d2_total += d_min[pair_0,pair_1]
            d_i_vecs[i,:] = self.lattice_0.get_cartesian_coords(v[pair_0,pair_1,:])
            d_min[pair_0,:] = np.inf*np.ones(n)
            d_min[:,pair_1] = np.inf*np.ones(n)
        if rtn_displacement_vecs:
            return d2_total,d_i_vecs
        else:
            return d2_total

    def transform_coords1(self,scale,euler0,euler1,euler2,xoff,yoff,zoff):
        return scale * self.cart_coords_1_twin @ Rotation.from_euler('XYZ',[euler0,euler1,euler2]).as_matrix().T + np.array([xoff,yoff,zoff])

    def objective(self,params):
        return self.get_nearest_pairs(self.transform_coords1(*params),rtn_displacement_vecs=False)

    def calc_projection_amplitudes(self,displacement_vectors,normalize=False):
        p_amps = []
        for _,v_111 in self.mirrors.values():
            e_111 = v_111 / np.sqrt(v_111 @ v_111)
            p_111 = np.mean(np.abs(displacement_vectors @ e_111))
            if normalize:
                p_111 /= self.struc_0_c_w
            p_amps.append(p_111)
        return sorted(p_amps,reverse=True)

    @property
    def struc_0_a_bcc(self):
        return (2*self.prim_vol_0)**(1/3)

    @property
    def struc_0_c_w(self):
        return 0.5*np.sqrt(3)*self.struc_0_a_bcc

def find_omega_distortion_amplitude(paired_strucs,rtn_projection_amplitudes=False):
    best_d2 = np.inf
    best_params = None
    is_best = False
    for twinned_strucs in paired_strucs:
        res = minimize(paired_strucs.objective,paired_strucs.init_params)
        if res.fun < best_d2:
            best_d2 = res.fun
            best_params = res.x
            is_best = True
        else:
            is_best = False
        #print(f'{paired_strucs.ref_lattice_desc}   \t{res.fun:.3f} {'*' if is_best else ''}')
    
    _,disp_vecs = paired_strucs.get_nearest_pairs(paired_strucs.transform_coords1(*best_params))
    p_111 = paired_strucs.calc_projection_amplitudes(disp_vecs,normalize=True)

    if rtn_projection_amplitudes:
        return p_111[0] - p_111[1], p_111
    else:
        return p_111[0] - p_111[1]
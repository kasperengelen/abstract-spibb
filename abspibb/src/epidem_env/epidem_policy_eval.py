"""
    MIT License

    Copyright (c) 2025 Kasper Engelen, Marnix Suilen, Guillermo A. Pérez

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
"""
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, diags, kron, identity, spmatrix, block_diag
from scipy.io import mmwrite, mmread
import subprocess

def row_to_diag_blocks(M):
    """
        Turn matrix into a diagonal matrix.
    """
    S, A = M.shape
    blocks = [diags(M[i].toarray().ravel()) for i in range(S)]
    return block_diag(blocks, format='csr')


def get_sparse_reward_vector(policy: csr_matrix, sa_rews: csr_matrix) -> csr_matrix:
    """
        Given a state and an action, retrieve the reward vector. This is the rewards
        for each successor state. The resulting representation is sparse.
    """

    # Assume Pi and R are both (n_s, n_a) csr_matrix
    # Elementwise multiplication
    r_sa = sa_rews
    n_s, n_a = r_sa.shape
    assert policy.shape == (n_s, n_a)

    # assert r_sa.shape == (self.num_states, self.num_actions)

    expected_reward_sa = policy.multiply(r_sa)  # still sparse

    assert isinstance(expected_reward_sa, csr_matrix), \
        f"Error: expected_reward_sa must be csr_matrix. Instead got {type(expected_reward_sa)}"

    # Sum over actions (axis=1) to get (n_s,) expected reward
    rew_vector = expected_reward_sa.sum(axis=1)

    # TODO: is there any more efficient way?
    rew_vector = csr_matrix(rew_vector)

    assert isinstance(rew_vector, csr_matrix), \
        f"Error: rew_vector must be csr_matrix. Instead got {type(rew_vector)}"

    assert rew_vector.shape == (n_s,) or rew_vector.shape == (n_s,1), \
        f"Error: unexpected shape {rew_vector.shape}. Expected shape ({n_s}, 1)"

    return rew_vector


def get_markov_chain_epidem(policy: csr_matrix, probs: csr_matrix):
    """
        Retrieve a Markov chain by applying a stochastic policy to an MDP, both in sparce representation.

        Policy is a (S,A) matrix with probabilities.
        Probs is a (S*A, S) matrix.

        We apply the following strategy:
            - convert the policy to an (S*A, S*A) diagonal matrix
            - multiply the (S*A, S*A) with the (S*A, S) policy
            - sum over the actions, to get (S,S)
    """

    assert isinstance(policy, csr_matrix)
    assert isinstance(probs, csr_matrix)

    assert len(policy.shape) == 2
    assert len(probs.shape) == 2

    n_s, n_a = policy.shape

    # P = (S*A,S)
    assert probs.shape == (n_s * n_a, n_s)

    # Step 1: Create a sparse diagonal matrix D of shape (n_s * n_a, n_s * n_a)
    diag_policy = row_to_diag_blocks(policy)

    assert diag_policy.shape == (n_s * n_a, n_s * n_a)
    assert isinstance(diag_policy, csr_matrix)

    # Step 2: Multiply diag_policy @ probs: each (s,a) row of P gets weighted by policy(s,a)
    weighted_probs = diag_policy @ probs  # shape: (n_s * n_a, n_s), still sparse

    assert isinstance(weighted_probs, csr_matrix)
    assert weighted_probs.shape == (n_s * n_a, n_s)

    # Step 3: Sum every n_a rows into n_s rows (one per state)
    S = kron(identity(n_s, format='csr'), np.ones((1, n_a)))

    # Final result
    markov_chain = S @ weighted_probs  # shape: (n_s, n_s), sparse
    markov_chain = markov_chain.tocsr()

    assert isinstance(markov_chain, csr_matrix)
    assert markov_chain.shape == (n_s, n_s)

    return markov_chain


def sparse_policy_eval(policy: csr_matrix, discount: float, n_s: int, n_a: int, probs: csr_matrix, rewards: csr_matrix,
                       prefix: str="", project_root: Path = Path(".")):
    """
        Solve the specified MDP

        The prefix is used to create a temporary subdirectory of "./working_dir/" in order to store the matrices.
        The dir 'working_dir' is located inside the current working directory of the script.

        The 'project_root' argument is used to find the Julia script. The Julia script is expected to be
        located at "<project_root>/juliaSolver/solveSparse.jl".
    """

    assert len(probs.shape) == 2
    assert len(policy.shape) == 2

    assert probs.shape == (n_s * n_a, n_s), f"Error: probs should have shape ({n_s * n_a}, {n_s}), got {probs.shape}."
    assert policy.shape == (n_s, n_a), f"Error: policy should have shape ({n_s}, {n_a}), got {policy.shape}."

    assert isinstance(policy, csr_matrix), f"{type(policy)} is not a CSR matrix"
    assert isinstance(probs, csr_matrix), f"{type(probs)} is not a CSR matrix"

    assert isinstance(rewards, csr_matrix), \
        f"Error: rewards must be csr_matrix. Instead got {type(rewards)}"

    assert rewards.shape == (n_s,) or rewards.shape == (n_s, 1), \
        f"Error: unexpected shape {rewards.shape}. Expected shape ({n_s}, 1)"

    num_states, num_actions = policy.shape
    assert probs.shape == (num_states*num_actions, num_states), \
        f"Error: probs must have shape (num_states*num_actions, num_states), instead got {probs.shape}."

    print(f"[{prefix}] Constructing Markov chain")
    markov_chain = get_markov_chain_epidem(policy=policy, probs=probs)

    assert isinstance(markov_chain, csr_matrix), f"{type(markov_chain)} is not a CSR matrix"
    assert markov_chain.shape == (n_s, n_s)

    I = identity(num_states, format='csr')
    lhs = I - discount * markov_chain
    rhs = rewards

    assert isinstance(lhs, spmatrix), f"Error: lhs must be spmatrix. Instead got {type(lhs)}"
    assert isinstance(rhs, spmatrix), f"Error: rhs must be spmatrix. Instead got {type(rhs)}"

    # print some information about the sparsity
    nnz_lhs = lhs.getnnz(axis=None)
    shape_lhs = lhs.shape
    nnz_rhs = rhs.getnnz(axis=None)
    shape_rhs = rhs.shape

    tmp_dir =  Path(f"./working_dir/tmp/{prefix}")

    if not tmp_dir.is_dir():
        tmp_dir.mkdir(parents=True)

    lhs_path = f"{tmp_dir}/lhs.mtx"
    rhs_path = f"{tmp_dir}/rhs.mtx"
    result_path = f"{tmp_dir}/result.mtx"

    # store the matrices in an ASCII format compatible with Julia
    mmwrite(lhs_path, lhs)
    mmwrite(rhs_path, rhs)

    print(f"[{prefix}] LHS shape:", shape_lhs, "LHS nnz:", nnz_lhs)
    print(f"[{prefix}] RHS shape:", shape_rhs, "RHS nnz:", nnz_rhs)

    print(f"[{prefix}] Solving Markov chain")

    julia_project_path = project_root / "juliaSolver"
    julia_solver_script = julia_project_path / "solveSparse.jl"

    # call GMRES solver in Julia.
    # subprocess.run(["julia", "--project=./juliaSolver/", "./juliaSolver/solveSparse.jl",
    subprocess.run(["julia", f"--project={julia_project_path}", str(julia_solver_script),
                    prefix, lhs_path, rhs_path, result_path])

    state_vals = mmread(result_path, spmatrix=True)
    print("Result shape:", state_vals.shape, "Result nnz:", state_vals.nnz)
    assert state_vals.shape == (num_states,) or state_vals.shape == (num_states, 1), \
        f"Error: expected result shape '{(num_states,)}' or '{(num_states,1)}' but instead got '{state_vals.shape}'"

    state_vals = csr_matrix(state_vals)

    assert isinstance(state_vals, spmatrix), f"Error: state_vals must be spmatrix. Instead got {type(state_vals)}"

    return state_vals

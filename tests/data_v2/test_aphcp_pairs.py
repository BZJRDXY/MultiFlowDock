import pytest

from multiflowdock.data_v2.aphcp_pairs import check_links, is_observation_hold, ligand_atoms


def _source(labels=('A', 'B'), occupancies=(0.6, 0.4)):
    rows = list(zip(labels, occupancies, strict=True))
    target = dict(members=[dict(identity=('L', 'source', '1', '12', 'A', '10', 'ABC'))],
                  atoms=[(0, 'C1', alt, 'C', i+10, occ) for i,(alt,occ) in enumerate(rows)],
                  xyz=[[i, 2, 3] for i in range(len(rows))])
    fields = ('id label_alt_id label_entity_id type_symbol auth_seq_id pdbx_PDB_ins_code occupancy '
              'label_asym_id label_comp_id label_atom_id auth_asym_id auth_comp_id auth_atom_id '
              'Cartn_x Cartn_y Cartn_z pdbx_formal_charge')
    cif = ['data_ligand', 'loop_'] + ['_atom_site.' + f for f in fields.split()]
    cif += [f'{i+1} {alt or "."} 12 C 10 ? {occ} L ABC C1 L ABC C1 {i} 2 3 ?'
            for i,(alt,occ) in enumerate(rows)]
    cif += ['loop_'] + ['_aphcp_atom.' + f for f in 'id source_id source_label source_author operator member'.split()]
    cif += [f'{i+1} {i+10} source A 1 0' for i in range(len(rows))]
    return target, '\n'.join(cif) + '\n'


def test_review_opt_in_retains_alternates_and_source_ids():
    target, cif = _source()
    with pytest.raises(ValueError, match='AMBIGUOUS_OR_LOW'):
        ligand_atoms(target, cif)
    code, atoms = ligand_atoms(target, cif, all_conformers=True)
    assert code == 'ABC'
    assert [(a['source_id'], a['alt'], a['occupancy']) for a in atoms] == [(10, 'A', 0.6), (11, 'B', 0.4)]
    target['xyz'][1][0] += 1
    with pytest.raises(ValueError, match='COORDINATE_MISMATCH'):
        ligand_atoms(target, cif, all_conformers=True)


def test_review_does_not_waive_atom_identity_or_duplicate_checks():
    with pytest.raises(ValueError, match='NONUNIQUE'):
        ligand_atoms(*_source(('A', 'A')), all_conformers=True)
    target, cif = _source()
    with pytest.raises(ValueError, match='ATOM_IDENTITY_MISMATCH'):
        ligand_atoms(target, cif.replace('L ABC C1', 'L ABC C2'), all_conformers=True)
    with pytest.raises(ValueError, match='AMBIGUOUS_OR_LOW'):
        ligand_atoms(*_source(occupancies=(0., 1.)), all_conformers=True)


def test_normal_conversion_still_rejects_unknown_connections():
    target, cif = _source(('',), (1.,))
    _, atoms = ligand_atoms(target, cif)
    assert 'alt' not in atoms[0] and 'occupancy' not in atoms[0]
    with pytest.raises(ValueError, match='UNRESOLVED_OMITTED_CONNECTION'):
        check_links(dict(links=[], omitted=[dict(kind='metalc')]), {10})
    with pytest.raises(ValueError, match='TARGET_CONNECTION_REQUIRES_REVIEW'):
        check_links(dict(links=[dict(source=dict(ends=[dict(id=10)], kind='covale'))], omitted=[]), {10})
    assert is_observation_hold(ValueError('APO_HOLO_ASSEMBLY_MAPPING_UNRESOLVED:case'))
    assert not is_observation_hold(ValueError('APHCP_PIN_MISMATCH:changed_source'))

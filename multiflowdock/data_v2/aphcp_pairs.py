"""Convert an APHCP observation in native axes, never an optimized or fitted pose."""
from __future__ import annotations

import json
from pathlib import Path

import gemmi
import numpy as np
from rdkit import Chem

from .aidocking import validate_identity_sdf_serialization_roundtrip
from .aphcp_archive import (CCD_SHA, DATASET, INDEX_SHA, KEY, RELEASE, SCOPE,
                            canonical_json_bytes, check_file, key_for, raw_id, sha256_bytes, sha256_file)
from .apobind_authority import (_attach_raw_geometry_and_validate_stereo,
                                _mol_sdf_bytes, _parse_ccd_component)
from .experimental_pairs import ExperimentalPairAdapter, prepare_pair, register_dataset_adapter


BLOCKS_SHA = 'e179be15ce123f5ba5e1e97ad13f48fda135b8488d536084176931200468a943'


def is_observation_hold(error):
    # Unknown conversion errors and changes in source identity invalidate the run.
    return str(error).partition(':')[0] in {
        'AMBIGUOUS_CHAIN_REGISTER', 'DUPLICATE_REGISTER_CHAIN', 'OVERLAPPING_REGISTER_SEGMENTS',
        'REGISTER_OUT_OF_BOUNDS', 'REGISTER_PAIR_COUNTS_CHANGED',
        'REGISTER_ASSIGNMENT_OR_COUNT_MISMATCH', 'DUPLICATE_AUTHOR_POSITION',
        'MULTIMEMBER_GRAPH_REQUIRED',
        'LIGAND_SOURCE_AMBIGUOUS_OR_LOW_OCCUPANCY', 'NONUNIQUE_LIGAND_ATOM_NAMES',
        'TARGET_CONNECTION_REQUIRES_REVIEW', 'UNRESOLVED_OMITTED_CONNECTION',
        'NO_EXACT_CCD_IDENTITY', 'INCOMPLETE_CCD_HEAVY_ATOM_SET', 'DISCONNECTED_CCD_GRAPH',
        'ELEMENT_OR_FORMAL_CHARGE_MISMATCH', 'OBSERVED_GRAPH_INCHIKEY_DIFFERS_FROM_IDENTITY',
        'LIGAND_CROSSWALK_MISMATCH', 'LIGAND_ATOM_IDENTITY_MISMATCH',
        'LIGAND_COORDINATE_MISMATCH', 'RAW_LIGAND_HAS_NO_HEAVY_ATOMS',
        'RAW_ENTRY_COORDINATE_MAPPING_INCOMPLETE', 'RAW_ENTRY_COORDINATE_MAPPING_HAS_NO_BIJECTION',
        'RAW_ENTRY_COORDINATE_MAPPING_IS_AMBIGUOUS', 'ENTRY_INSTANCE_NOT_USABLE',
        'ENTRY_INSTANCE_DUPLICATE_ATOM_ID', 'ENTRY_INSTANCE_MISSING_CCD_ATOM_ID',
        'ENTRY_CCD_ELEMENT_MISMATCH', 'RAW_CCD_HEAVY_ATOM_COUNT_MISMATCH',
        'RAW_LIGAND_COORDINATE_NONFINITE',
        'OFFICIAL_CCD_ATOM_STEREO_CONFLICT', 'OFFICIAL_CCD_ATOM_STEREO_UNRESOLVED',
        'OFFICIAL_CCD_BOND_STEREO_CONFLICT', 'OFFICIAL_CCD_BOND_STEREO_UNRESOLVED',
        'OFFICIAL_CCD_STEREO_CIP_LABELING_UNRESOLVED',
        'OFFICIAL_CCD_STRICT_SANITIZE_FAILED', 'CCD_UNSUPPORTED_BOND_ORDER',
        'CCD_ATOM_ID_EMPTY_OR_DUPLICATE', 'CCD_UNKNOWN_ELEMENT', 'CCD_FORMAL_CHARGE_MISSING',
        'CCD_DUPLICATE_BOND', 'UNSUPPORTED_AUTHOR_RESIDUE_ID', 'TOO_MANY_PDB_CHAINS',
        'UNMAPPED_EXPORTED_CHAIN', 'MISSING_MAPPED_CHAIN', 'EMPTY_NORMALIZED_PROTEIN',
        'DUPLICATE_CONVERTED_ATOM', 'PDB_ATOM_IDENTITY_CHANGED', 'PDB_COORDINATE_CHANGED',
        'NONINJECTIVE_PAIR_CHAIN_MAPPING', 'TARGET_RESIDUE_IDENTITY_MISMATCH',
        'AUTHORITY_RESIDUE_PAIRS_NOT_INJECTIVE', 'TARGET_RESIDUE_KEY_NOT_UNIQUE',
        'RESIDUE_NUMBER_NOT_PDB_REPRESENTABLE', 'ATOM_COUNT_NOT_PDB_REPRESENTABLE',
        'AUTHORITY_RESIDUE_IDENTITY_MISMATCH', 'PT_MAPPING_CONTRACT_NOT_MET',
        'NORMALIZED_PT_MAPPER_DISAGREES_WITH_AUTHORITY', 'PT_MAPPER_MISSING_CONFIRMED_CHAIN',
        'PROTEIN_TARGET_CONTRACT_FAILED', 'APO_HOLO_ASSEMBLY_MAPPING_UNRESOLVED',
        'PT_MAPPER_DISAGREES_WITH_CONFIRMED_CHAIN_PAIR', 'NO_DISJOINT_PDB_TARGET_RESIDUE_ID',
    }


def dictionary(folder):
    path = folder / 'blocks.json'
    check_file(path, BLOCKS_SHA)
    payload = json.loads(path.read_bytes())
    if (payload['archive_sha256'], payload['index_sha256']) != (CCD_SHA, INDEX_SHA):
        raise ValueError('WRONG_CCD_OR_INDEX')
    return payload['blocks']


def paired_residues(register, assignment):
    """Match the deposited register, not equal residue numbers or nearest atoms."""
    result = []
    common = 0
    found = {}
    for pair in register['pairs']:
        h, a = pair['holo'], pair['apo']
        if h['instance'] in found or a['instance'] in found.values():
            raise ValueError('DUPLICATE_REGISTER_CHAIN')
        found[h['instance']] = a['instance']
        if pair['nopt'] != 1 or pair['conflicts']:
            raise ValueError('AMBIGUOUS_CHAIN_REGISTER')
        end_h = end_a = n_common = n_same = 0
        for i, j, n in pair['segments']:
            if i <= end_h or j <= end_a or n <= 0:
                raise ValueError('OVERLAPPING_REGISTER_SEGMENTS')
            end_h, end_a = i+n-1, j+n-1
            if end_h > len(h['deposited']) or end_a > len(a['deposited']):
                raise ValueError('REGISTER_OUT_OF_BOUNDS')
            for x, y in zip(range(i, i+n), range(j, j+n)):
                hs = h['observations'].get(str(x))
                at = a['observations'].get(str(y))
                if not hs or not at or not (hs[2] & at[2] & 2):
                    continue
                n_common += 1
                if (hs[1] == at[1] == h['deposited'][x-1] == a['deposited'][y-1]
                        and hs[1] not in ('X', '?', 'UNK')):
                    n_same += 1
                    result.append([a['instance'] + '_' + at[0], h['instance'] + '_' + hs[0]])
        if (n_common, n_same) != (pair['common_ca'], pair['same_ca']):
            raise ValueError('REGISTER_PAIR_COUNTS_CHANGED')
        common += n_common
    if found != assignment or not found or (common, len(result)) != (register['common_ca'], register['same_ca']):
        raise ValueError('REGISTER_ASSIGNMENT_OR_COUNT_MISMATCH')
    if any(len({x[i] for x in result}) != len(result) for i in (0, 1)):
        raise ValueError('DUPLICATE_AUTHOR_POSITION')
    return result


def check_record(row, record, assets, science):
    # The frozen reader has already authenticated the release. Cross-check the
    # index as well: a valid observation under a different key is not a match.
    from triplet_science import identity
    e = record['evidence']
    source = e['source']
    if (any(row[k] != record[k] for k in (*KEY[1:], 'scope', 'trial', 'flags'))
            or any(row[k] != source[k] for k in ('apo_pdb', 'holo_pdb', 'apo_sha', 'holo_sha',
                                                 'cid', 'mid', 'role', 'layer'))
            or source['chemistry'] != row['chem'] or record['motion'] != 'measured'
            or identity(record) != science['assignment'] or science['scope'] != SCOPE
            or science['key'] != [row[k] for k in ('trial', *KEY[1:])]
            or len(science['assignment']) != row['nchain']):
        raise RuntimeError('INDEX_AND_NATIVE_OBSERVATION_DISAGREE')
    if record['assets'] != science['assets'] or set(assets) != {'apo', 'holo', 'ligand'}:
        raise RuntimeError('WRONG_APHCP_ASSET_SET')
    for role, data in assets.items():
        parent = 'apo' if role == 'apo' else 'holo'
        block = gemmi.cif.read_string(data).sole_block()
        if (sha256_bytes(data) != record['assets'][role]
                or block.find_value('_entry.id') != row[parent + '_pdb']
                or block.find_value('_aphcp_source.role') != role
                or block.find_value('_aphcp_source.source_sha256') != row[parent + '_sha']):
            raise RuntimeError('NATIVE_ASSET_BINDING_MISMATCH:' + role)


def _id_rows(block, name):
    data = block.get_mmcif_category(name)
    rows = {values['id']: values for values in
            (dict(zip(data, fields)) for fields in zip(*data.values()))}
    if not rows or len(rows) != len(data['id']):
        raise ValueError('DUPLICATE_OR_EMPTY_ATOM_ID:' + name)
    return rows


def ligand_atoms(target, cif, *, all_conformers=False):
    if len(target['members']) != 1:
        raise ValueError('MULTIMEMBER_GRAPH_REQUIRED')
    inst, label, operator, entity, author, seq, code = target['members'][0]['identity']
    block = gemmi.cif.read_string(cif).sole_block()
    atoms = _id_rows(block, '_atom_site.')
    cross = _id_rows(block, '_aphcp_atom.')
    by_source = {int(r['source_id']): k for k, r in cross.items()}
    if (atoms.keys() != cross.keys() or len(by_source) != len(atoms)
            or len(atoms) != len(target['atoms']) or len(atoms) != len(target['xyz'])):
        raise ValueError('LIGAND_CROSSWALK_MISMATCH')
    result = []
    for (member, name, alt, element, serial, occ), xyz in zip(target['atoms'], target['xyz']):
        if (member != 0 or serial not in by_source or not np.isfinite(occ)
                or (not all_conformers and (alt or occ < 0.5)) or (all_conformers and not 0 < occ <= 1)):
            raise ValueError('LIGAND_SOURCE_AMBIGUOUS_OR_LOW_OCCUPANCY')
        k = by_source.pop(serial)
        atom, ref = atoms[k], cross[k]
        if ([ref['source_label'], ref['source_author'], ref['operator'], ref['member']]
                != [label, author, operator, '0'] or (atom['label_alt_id'] or '') != (alt or '')
                or atom['label_entity_id'] != entity or atom['type_symbol'].upper() != element.upper()
                or atom['auth_seq_id'] + (atom['pdbx_PDB_ins_code'] or '') != seq
                or abs(float(atom['occupancy']) - occ) > 1e-6
                or any([atom[p+'asym_id'], atom[p+'comp_id'], atom[p+'atom_id']] != [inst, code, name]
                       for p in ('label_', 'auth_'))):
            raise ValueError('LIGAND_ATOM_IDENTITY_MISMATCH')
        actual = [float(atom['Cartn_' + axis]) for axis in 'xyz']
        if not np.isfinite(actual).all() or not np.allclose(actual, xyz, rtol=0, atol=1e-6):
            raise ValueError('LIGAND_COORDINATE_MISMATCH')
        result.append(dict(name=name, element=element.upper(), source_id=serial, cif_id=k,
                           xyz=actual, charge=atom['pdbx_formal_charge']))
        if all_conformers:
            result[-1].update(alt=alt or '', occupancy=occ)
    if len({(a['name'], a.get('alt')) for a in result}) != len(result):
        raise ValueError('NONUNIQUE_LIGAND_ATOM_NAMES')
    return code, result


def check_links(chemistry, source_ids):
    for link in chemistry['links']:
        src = link['source']
        if not any(int(end['id']) in source_ids for end in src['ends']):
            continue
        if src['kind'].startswith(('covale', 'disulf', 'metalc')):
            raise ValueError('TARGET_CONNECTION_REQUIRES_REVIEW:' + src['kind'])
    # Omitted links contain no atom numbers. We cannot assign them to the
    # receptor by default, nor claim that they involve the ligand.
    if any(link['kind'].startswith(('covale', 'disulf', 'metalc')) for link in chemistry['omitted'] or []):
        raise ValueError('UNRESOLVED_OMITTED_CONNECTION')


def validated_ligand(row, e, ligand_cif, folder, blocks):
    code, atoms = ligand_atoms(e['target'], ligand_cif)
    check_links(e['chemistry'], {a['source_id'] for a in atoms})
    return validate_mapped_ligand(row, code, atoms, folder, blocks)


def validate_mapped_ligand(row, code, atoms, folder, blocks):
    """Require one complete, connected, identity-matched ligand conformer."""
    if row['chem'] != 'ccd:' + code or row['state'] != 'exact' or not row['ikey'] or code not in blocks:
        raise ValueError('NO_EXACT_CCD_IDENTITY')
    path = folder / (code + '.cif')
    check_file(path, blocks[code])
    ccd = _parse_ccd_component(path, code)
    heavy = {gemmi.cif.as_string(ccd['full_atom_ids'][i]): j for j, i in enumerate(ccd['heavy_to_full'])}
    if len(atoms) != len(ccd['heavy_to_full']) or set(heavy) != {a['name'] for a in atoms}:
        raise ValueError('INCOMPLETE_CCD_HEAVY_ATOM_SET')
    order = [heavy[a['name']] for a in atoms]
    raw = Chem.RenumberAtoms(ccd['mol'], order)
    if len(Chem.GetMolFrags(raw)) != 1:
        raise ValueError('DISCONNECTED_CCD_GRAPH')
    conf = Chem.Conformer(len(order))
    for j, atom in enumerate(atoms):
        ref = raw.GetAtomWithIdx(j)
        if (atom['element'] != ref.GetSymbol().upper() or
                (atom['charge'] and int(atom['charge']) != ref.GetFormalCharge())):
            raise ValueError('ELEMENT_OR_FORMAL_CHARGE_MISMATCH')
        conf.SetAtomPosition(j, atom['xyz'])
    raw.AddConformer(conf)
    target, stereo = _attach_raw_geometry_and_validate_stereo(
        ccd=ccd, raw_mol=raw, raw_heavy_indices=range(len(order)), raw_to_ccd_heavy=order)
    if Chem.MolToInchiKey(target) != row['ikey']:
        raise ValueError('OBSERVED_GRAPH_INCHIKEY_DIFFERS_FROM_IDENTITY')
    sdf = _mol_sdf_bytes(target)
    validate_identity_sdf_serialization_roundtrip(target, serialized_payload=sdf)
    validate_identity_sdf_serialization_roundtrip(target)
    restored = Chem.MolFromMolBlock(sdf.decode(), removeHs=False, sanitize=True)
    if restored is None or not np.allclose(restored.GetConformer().GetPositions(), conf.GetPositions(),
                                           rtol=0, atol=0.000051):
        raise ValueError('SDF_COORDINATES_CHANGED')
    return sdf, dict(code=code, block_sha256=blocks[code], atoms=atoms, source_to_ccd_heavy=order,
                     stereo=stereo, ikey=row['ikey'], sdf_sha256=sha256_bytes(sdf))


def prepare_observation(row, native, root, folder, blocks):
    record, assets, science, _ = native
    check_record(row, record, assets, science)
    e = record['evidence']
    mapping = science['assignment']
    pairs = paired_residues(e['register'], mapping)
    sdf, ligand = validated_ligand(row, e, assets['ligand'], folder, blocks)
    return materialize_pair(row, native, root, pairs, sdf, ligand)


def materialize_pair(row, native, root, pairs, sdf, ligand):
    from .pt_builder import _check_protein_mapping_before_seed
    record, assets, science, _ = native
    mapping = science['assignment']
    sample = row['raw_sample_id']
    source = root / 'native' / sample
    source.mkdir(parents=True, exist_ok=False)
    for side in ('apo', 'holo'):
        (source / (side + '_protein.cif')).write_bytes(assets[side])
    (source / 'holo_ligand.cif').write_bytes(assets['ligand'])
    (source / 'holo_ligand.sdf').write_bytes(sdf)
    pair = dict(candidate_id=row['sid'], scope=row['scope'], observation=row, assets=record['assets'],
                chain_mapping=mapping, authoritative_target_residue_pairs=pairs,
                authority='APHCP_DEPOSITED_REGISTER', ligand=ligand, ccd_sha256=CCD_SHA)
    (source / 'pair.json').write_bytes(canonical_json_bytes(pair))
    ready = root / 'staging' / sample
    report = prepare_pair(source, ready)
    # This branch uses the same target-only renumbering, but no SIFTS input.
    report['target_residue_id_normalization']['protocol'] = 'aphcp-register-target-only-residue-id-normalization-v1'
    report['authority'] = pair['authority']
    (ready / 'conversion.json').write_bytes(canonical_json_bytes(report))
    _check_protein_mapping_before_seed(ready / 'apo.pdb', ready / 'holo.pdb')
    receipt = dict(observation=row, pair_sha256=sha256_file(source / 'pair.json'),
                   mapped_residues=len(pairs), ligand_atoms=len(ligand['atoms']),
                   prepared={k: sha256_file(ready / k) for k in ('apo.pdb','holo.pdb','ligand.sdf','conversion.json')})
    (ready / 'aphcp.json').write_bytes(canonical_json_bytes(receipt))
    ready.rename(root / 'prepared' / sample)
    return receipt


class APHCPAdapter(ExperimentalPairAdapter):
    protocol = 'aphcp-native-register-ccd-v1'

    def discover_sample(self, sample_dir, *, release):
        p = Path(sample_dir)
        info = json.loads((p / 'aphcp.json').read_bytes())
        row = info['observation']
        if (release != RELEASE or row['raw_sample_id'] != p.name or raw_id(key_for(row)) != p.name
                or row['measured'] != 1 or row['scope'] != SCOPE or row['flags'] & 255
                or set(info['prepared']) != {'apo.pdb', 'holo.pdb', 'ligand.sdf', 'conversion.json'}):
            raise ValueError('INVALID_PREPARED_APHCP_BINDING')
        for name, digest in info['prepared'].items():
            check_file(p / name, digest)
        if json.loads((p / 'conversion.json').read_bytes())['candidate_id'] != row['sid']:
            raise ValueError('WRONG_PREPARED_LIGAND_INSTANCE')
        return super().discover_sample(p, release=release)


register_dataset_adapter(APHCPAdapter(DATASET))

import { Tensor } from '../source/base.js';
import assert from 'node:assert/strict';
import { test } from 'node:test';

const tensor = (stride, values, dimensions = [2, 3]) => new Tensor({
    type: { dataType: 'float32', shape: { dimensions } },
    stride,
    values: new Uint8Array(new Float32Array(values).buffer)
});

test('overlapping rows share two stored elements', () => {
    assert.deepEqual(tensor([1, 1], [1, 2, 3, 4]).value, [[1, 2, 3], [2, 3, 4]]);
});

test('overlapping rows can be formatted', () => {
    assert.doesNotThrow(() => tensor([1, 1], [1, 2, 3, 4]).toString());
});

test('zero row stride broadcasts one row', () => {
    assert.deepEqual(tensor([0, 1], [1, 2, 3]).value, [[1, 2, 3], [1, 2, 3]]);
});

test('contiguous rows use six stored elements', () => {
    assert.deepEqual(tensor([3, 1], [1, 2, 3, 4, 5, 6]).value, [[1, 2, 3], [4, 5, 6]]);
});

test('overlapping rows still require the fourth stored element', () => {
    assert.throws(() => tensor([1, 1], [1, 2, 3]).value, /Invalid tensor data size/);
});

test('padded rows require storage through the last column', () => {
    assert.throws(() => tensor([4, 1], [1, 2, 3, 0, 4, 5]).value, /Invalid tensor data size/);
});

test('empty rows require no storage', () => {
    assert.deepEqual(tensor([3, 1], [], [2, 0]).value, [[], []]);
});

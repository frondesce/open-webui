import { afterEach, describe, expect, it, vi } from 'vitest';
import { getModels } from './index';

const serverPreset = {
	id: 'shared-model',
	name: 'Administrator preset',
	info: { params: { system: 'Administrator prompt' } }
};

const connections = (ids: string[], enable = true) => ({
	OPENAI_API_BASE_URLS: ['https://gateway.example/v1'],
	OPENAI_API_CONFIGS: { 0: { model_ids: ids, enable } }
});

afterEach(() => {
	vi.unstubAllGlobals();
});

describe('personal model selection', () => {
	it('keeps the administrator preset and skips upstream discovery when the IDs are blank', async () => {
		const fetch = vi.fn().mockResolvedValue(Response.json({ data: [serverPreset] }));
		vi.stubGlobal('fetch', fetch);

		expect(await getModels('session', connections([]))).toEqual([serverPreset]);
		expect(fetch).toHaveBeenCalledTimes(1);
		expect(String(fetch.mock.calls[0][0])).toContain('/api/models');
	});

	it('uses a complete personal model only while its ID is set and its connection is enabled', async () => {
		vi.stubGlobal(
			'fetch',
			vi.fn(() => Promise.resolve(Response.json({ data: [serverPreset] })))
		);

		expect(await getModels('session', connections(['shared-model', 'personal-model']))).toEqual(
			['shared-model', 'personal-model'].map((id) => ({
				id,
				name: id,
				owned_by: 'openai',
				openai: { id },
				urlIdx: 0,
				direct: true
			}))
		);
		expect(await getModels('session', connections(['shared-model'], false))).toEqual([
			serverPreset
		]);
		expect(await getModels('session', connections([]))).toEqual([serverPreset]);
	});
});

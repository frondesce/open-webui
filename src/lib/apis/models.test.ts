import { afterEach, describe, expect, it, vi } from 'vitest';
import { getModels } from './index';

const serverPreset = {
	id: 'shared-model',
	name: 'Administrator preset',
	info: { params: { system: 'Administrator prompt' } }
};

afterEach(() => {
	vi.unstubAllGlobals();
});

describe('personal model selection', () => {
	it('uses the administrator preset from the server catalog', async () => {
		const fetch = vi.fn().mockResolvedValue(Response.json({ data: [serverPreset] }));
		vi.stubGlobal('fetch', fetch);

		expect(await getModels('session')).toEqual([serverPreset]);
		expect(fetch).toHaveBeenCalledTimes(1);
		expect(String(fetch.mock.calls[0][0])).toContain('/api/models');
	});

	it('uses a personal replacement directly from the server catalog', async () => {
		const personalModel = {
			id: 'shared-model',
			name: 'shared-model',
			owned_by: 'openai',
			openai: { id: 'shared-model' },
			personal_billing_model: true
		};
		const fetch = vi.fn().mockResolvedValue(Response.json({ data: [personalModel] }));
		vi.stubGlobal('fetch', fetch);

		expect(await getModels('session')).toEqual([personalModel]);
		expect(fetch).toHaveBeenCalledTimes(1);
	});
});

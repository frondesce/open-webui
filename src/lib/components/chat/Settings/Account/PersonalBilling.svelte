<script context="module" lang="ts">
	let latestModelRefresh = 0;
</script>

<script lang="ts">
	import { getContext, onMount } from 'svelte';
	import { toast } from 'svelte-sonner';
	import { getModels } from '$lib/apis';
	import { getErrorMessage } from '$lib/apis/openai';
	import { getPersonalBilling, updatePersonalBilling } from '$lib/apis/users';
	import { getAccessToken } from '$lib/stores/session';
	import { models } from '$lib/stores';
	import SensitiveInput from '$lib/components/common/SensitiveInput.svelte';
	import Textarea from '$lib/components/common/Textarea.svelte';
	import UserSettingField from '../UserSettingField.svelte';
	import UserSettingSection from '../UserSettingSection.svelte';

	const i18n = getContext<typeof import('$lib/i18n').default>('i18n');
	const actionClass =
		'shrink-0 rounded-lg px-2 py-1 text-xs text-base-600 transition-colors hover:bg-base-100 disabled:opacity-50 dark:text-base-400 dark:hover:bg-base-800';

	export let saving = false;

	let key = '';
	let hasKey = false;
	let removeKey = false;
	let loaded = false;
	let modelIds = '';
	let savedModelIds = '';

	const load = (settings: Awaited<ReturnType<typeof getPersonalBilling>>) => {
		hasKey = settings.has_key;
		modelIds = savedModelIds = settings.model_ids.join('\n');
	};

	onMount(async () => {
		try {
			load(await getPersonalBilling(getAccessToken()));
			loaded = true;
		} catch (error) {
			toast.error(getErrorMessage(error));
		}
	});

	export async function saveChanges(token: string) {
		const value = removeKey ? '' : key.trim() || undefined;
		if (!loaded || (value === undefined && modelIds === savedModelIds)) return;

		try {
			load(await updatePersonalBilling(token, modelIds.split('\n'), value));
			key = '';
			removeKey = false;
		} catch (error) {
			toast.error(getErrorMessage(error));
			return false;
		}

		const refresh = ++latestModelRefresh;
		void getModels(token)
			.then((list) => {
				if (refresh === latestModelRefresh) models.set(list);
			})
			.catch((error) => {
				if (refresh === latestModelRefresh) toast.error(getErrorMessage(error));
			});
		return true;
	}
</script>

<UserSettingSection title={$i18n.t('Personal billing')}>
	<UserSettingField
		label={$i18n.t('New API key')}
		forId={removeKey ? '' : 'personal-billing-key'}
		description={removeKey
			? $i18n.t(
					'New API requests will use the administrator key if your account has permission. Otherwise, add a new key to use the service.'
				)
			: ''}
	>
		<div class="flex items-center gap-2">
			{#if removeKey}
				<div class="flex-1 text-xs text-base-700 dark:text-base-300" role="status">
					{$i18n.t('API key will be removed when you save.')}
				</div>
			{:else}
				<SensitiveInput
					id="personal-billing-key"
					bind:value={key}
					type="password"
					variant="settings"
					readOnly={saving || !loaded}
					screenReader={false}
					placeholder={hasKey ? $i18n.t('API key configured') : $i18n.t('New API key')}
				/>
			{/if}
			{#if hasKey}
				<button
					type="button"
					class={actionClass}
					disabled={saving}
					on:click={() => (removeKey = !removeKey)}
					>{removeKey ? $i18n.t('Undo') : $i18n.t('Remove API key')}</button
				>
			{/if}
		</div>
	</UserSettingField>
	<UserSettingField
		label={$i18n.t('Model IDs')}
		forId="personal-billing-models"
		description={$i18n.t(
			'Enter one model ID per line to override matching shared models. Leave empty to use administrator models.'
		)}
	>
		<Textarea
			id="personal-billing-models"
			bind:value={modelIds}
			disabled={saving || !loaded}
			rows={2}
			spellcheck={false}
			className="w-full resize-y rounded-lg border border-gray-100/50 bg-gray-50/40 px-2 py-1.5 text-xs text-gray-700 outline-hidden dark:border-white/[0.04] dark:bg-white/[0.03] dark:text-gray-300"
		/>
	</UserSettingField>
</UserSettingSection>

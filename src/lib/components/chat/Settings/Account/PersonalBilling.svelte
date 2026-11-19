<script lang="ts">
	import { getContext, onMount } from 'svelte';
	import { toast } from 'svelte-sonner';
	import { getModels } from '$lib/apis';
	import { getErrorMessage } from '$lib/apis/openai';
	import { getPersonalBilling, updatePersonalBilling } from '$lib/apis/users';
	import { models } from '$lib/stores';
	import SensitiveInput from '$lib/components/common/SensitiveInput.svelte';
	import Textarea from '$lib/components/common/Textarea.svelte';
	import UserSettingField from '../UserSettingField.svelte';
	import UserSettingSection from '../UserSettingSection.svelte';

	const i18n = getContext<typeof import('$lib/i18n').default>('i18n');
	const actionClass =
		'text-xs text-gray-500 transition-colors hover:text-gray-900 disabled:opacity-50 dark:hover:text-white';

	let key = '';
	let hasKey = false;
	let busy = true;
	let loaded = false;
	let modelIds = '';
	let savedModelIds = '';

	const load = (settings: Awaited<ReturnType<typeof getPersonalBilling>>) => {
		hasKey = settings.has_key;
		modelIds = savedModelIds = settings.model_ids.join('\n');
	};

	onMount(async () => {
		try {
			load(await getPersonalBilling(localStorage.token));
			loaded = true;
		} catch (error) {
			toast.error(getErrorMessage(error));
		} finally {
			busy = false;
		}
	});

	const save = async (value?: string) => {
		busy = true;
		try {
			load(await updatePersonalBilling(localStorage.token, modelIds.split('\n'), value));
			key = '';
			toast.success($i18n.t('Saved'));
			void getModels(localStorage.token)
				.then(models.set)
				.catch((error) => {
					toast.error(getErrorMessage(error));
				});
		} catch (error) {
			toast.error(getErrorMessage(error));
		} finally {
			busy = false;
		}
	};
</script>

<UserSettingSection title={$i18n.t('Personal billing')}>
	<UserSettingField label={$i18n.t('New API key')} forId="personal-billing-key">
		<SensitiveInput
			id="personal-billing-key"
			bind:value={key}
			type="password"
			variant="settings"
			required={false}
			readOnly={busy || !loaded}
			screenReader={false}
			placeholder={hasKey ? $i18n.t('API key configured') : $i18n.t('New API key')}
		/>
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
			disabled={busy || !loaded}
			rows={2}
			spellcheck={false}
			className="w-full resize-y rounded-lg border border-gray-100/50 bg-gray-50/40 px-2 py-1.5 text-xs text-gray-700 outline-hidden dark:border-white/[0.04] dark:bg-white/[0.03] dark:text-gray-300"
		/>
	</UserSettingField>
	<div class="flex justify-end gap-3">
		{#if hasKey}
			<button type="button" class={actionClass} disabled={busy} on:click={() => save('')}
				>{$i18n.t('Remove API key')}</button
			>
		{/if}
		<button
			type="button"
			class={actionClass}
			disabled={busy || !loaded || (!key.trim() && modelIds === savedModelIds)}
			on:click={() => save(key.trim() || undefined)}>{$i18n.t('Save')}</button
		>
	</div>
</UserSettingSection>

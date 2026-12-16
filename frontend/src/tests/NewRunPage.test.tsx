import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, act } from '@testing-library/react';
import { NewRunPage } from '../pages/NewRunPage';
import { runsApi } from '../api/runs';
import { repositoriesApi } from '../api/repositories';

vi.mock('../api/runs', () => ({
  runsApi: {
    createRun: vi.fn(),
  },
}));

vi.mock('../api/repositories', () => ({
  repositoriesApi: {
    register: vi.fn(),
  },
}));

const mockedCreateRun = runsApi.createRun as unknown as ReturnType<typeof vi.fn>;
const mockedRegisterRepository = repositoriesApi.register as unknown as ReturnType<typeof vi.fn>;

describe('NewRunPage - repository_id wiring', () => {
  beforeEach(() => {
    mockedCreateRun.mockReset();
    mockedCreateRun.mockResolvedValue({ run_id: 'run_123', status: 'RUNNING' });
    mockedRegisterRepository.mockReset();
    mockedRegisterRepository.mockResolvedValue({
      id: 'acme-org/widgets-service',
      organization_id: 'default-org',
      name: 'widgets-service',
      default_branch: 'main',
      allowed_branches: ['main'],
      is_private: true,
      is_authorized: true,
      has_token: false,
    });
  });

  const fillAndSubmit = async (repoValue: string | null, taskMessage = 'Fix the bug') => {
    const onRunCreated = vi.fn();
    render(<NewRunPage onRunCreated={onRunCreated} />);

    const repoInput = screen.getByLabelText('Target GitHub Repository') as HTMLInputElement;
    if (repoValue !== null) {
      fireEvent.change(repoInput, { target: { value: repoValue } });
    }

    const taskInput = screen.getByLabelText('Task Directive / Issue Description');
    fireEvent.change(taskInput, { target: { value: taskMessage } });

    const submitBtn = screen.getByText('Launch Autonomous Run').closest('button')!;
    await act(async () => {
      fireEvent.click(submitBtn);
    });

    return onRunCreated;
  };

  it('includes the exact repository_id (unsplit, unmodified) alongside project_id and metadata.github_repo', async () => {
    await fillAndSubmit('acme-org/widgets-service');

    expect(mockedCreateRun).toHaveBeenCalledTimes(1);
    const payload = mockedCreateRun.mock.calls[0][0];

    expect(payload.repository_id).toBe('acme-org/widgets-service');
    // project_id keeps its existing derived (split-by-org) behavior - untouched.
    expect(payload.project_id).toBe('widgets-service');
    // metadata.github_repo keeps its existing raw-repo behavior - untouched.
    expect(payload.metadata.github_repo).toBe('acme-org/widgets-service');
  });

  it('never derives/truncates repository_id from the repo name - it matches the full raw input, not just the project_id half', async () => {
    await fillAndSubmit('another-org/some-repo');
    const payload = mockedCreateRun.mock.calls[0][0];

    expect(payload.repository_id).toBe('another-org/some-repo');
    expect(payload.repository_id).not.toBe(payload.project_id);
  });

  it('blocks submission and surfaces error when the repo field contains only whitespace', async () => {
    await fillAndSubmit('   ');
    expect(mockedCreateRun).not.toHaveBeenCalled();
    expect(mockedRegisterRepository).not.toHaveBeenCalled();
    expect(screen.getByText(/Please provide a valid GitHub repository/i)).toBeTruthy();
  });

  it('blocks submission when the repo field is empty', async () => {
    await fillAndSubmit('');
    expect(mockedCreateRun).not.toHaveBeenCalled();
    expect(mockedRegisterRepository).not.toHaveBeenCalled();
  });

  it('surfaces error when form is submitted with an empty repo field', async () => {
    render(<NewRunPage onRunCreated={vi.fn()} />);
    const taskInput = screen.getByLabelText('Task Directive / Issue Description');
    fireEvent.change(taskInput, { target: { value: 'Fix the bug' } });
    const form = screen.getByRole('button', { name: /Launch Autonomous Run/i }).closest('form')!;
    await act(async () => {
      fireEvent.submit(form);
    });
    expect(mockedCreateRun).not.toHaveBeenCalled();
    expect(mockedRegisterRepository).not.toHaveBeenCalled();
    expect(screen.getByText(/Please provide a valid GitHub repository/i)).toBeTruthy();
  });

  it('registers/authorizes the target repository for the tenant before dispatching the run', async () => {
    await fillAndSubmit('acme-org/widgets-service');

    expect(mockedRegisterRepository).toHaveBeenCalledTimes(1);
    expect(mockedRegisterRepository).toHaveBeenCalledWith({ repo_full_name: 'acme-org/widgets-service' });
    expect(mockedCreateRun).toHaveBeenCalledTimes(1);
  });

  it('surfaces a registration failure and never dispatches the run', async () => {
    mockedRegisterRepository.mockRejectedValueOnce(
      new Error("Permission denied: Role 'VIEWER' lacks REPO_MANAGE permission.")
    );

    await fillAndSubmit('acme-org/widgets-service');

    expect(mockedCreateRun).not.toHaveBeenCalled();
    expect(screen.getByText(/lacks REPO_MANAGE permission/)).toBeTruthy();
  });

  it('initializes with an empty repo field, displays helper text, and handles valid submission with project_id override', async () => {
    const onRunCreated = vi.fn();
    render(<NewRunPage onRunCreated={onRunCreated} />);

    // Default repo value is an empty string
    const repoInput = screen.getByLabelText('Target GitHub Repository') as HTMLInputElement;
    expect(repoInput.value).toBe('');
    expect(screen.getByText(/Must be an existing repository accessible to your configured GitHub credentials/i)).toBeTruthy();

    fireEvent.change(repoInput, { target: { value: 'custom-org/custom-repo' } });

    const projectIdInput = screen.getByLabelText('Workspace Project Identifier (Optional)');
    fireEvent.change(projectIdInput, { target: { value: 'custom-project' } });

    const taskInput = screen.getByLabelText('Task Directive / Issue Description');
    fireEvent.change(taskInput, { target: { value: 'Add a feature' } });

    const submitBtn = screen.getByText('Launch Autonomous Run').closest('button')!;
    await act(async () => {
      fireEvent.click(submitBtn);
    });

    expect(mockedRegisterRepository).toHaveBeenCalledWith({ repo_full_name: 'custom-org/custom-repo' });
    expect(mockedCreateRun).toHaveBeenCalledTimes(1);
    const payload = mockedCreateRun.mock.calls[0][0];
    expect(payload.project_id).toBe('custom-project');
    expect(payload.repository_id).toBe('custom-org/custom-repo');
    expect(payload.metadata.github_repo).toBe('custom-org/custom-repo');
    expect(onRunCreated).toHaveBeenCalledWith('run_123');
  });
});

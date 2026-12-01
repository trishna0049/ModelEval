import { createBrowserRouter } from 'react-router'

import { AppShell } from '@/components/layout/app-shell'
import { ActiveLearningPage } from '@/pages/ActiveLearningPage'
import { AnnotationPage } from '@/pages/AnnotationPage'
import { DatasetDetailPage } from '@/pages/DatasetDetailPage'
import { DatasetsPage } from '@/pages/DatasetsPage'
import { DiagnosisPage } from '@/pages/DiagnosisPage'
import { ExperimentsPage } from '@/pages/ExperimentsPage'
import { ModelRunPage } from '@/pages/ModelRunPage'
import { ModelsPage } from '@/pages/ModelsPage'
import { MonitoringPage } from '@/pages/MonitoringPage'
import { MonitoringRunPage } from '@/pages/MonitoringRunPage'
import { NotFoundPage } from '@/pages/NotFoundPage'
import { OverviewPage } from '@/pages/OverviewPage'
import { RemediationPage } from '@/pages/RemediationPage'

export const router = createBrowserRouter([
  {
    path: '/',
    element: <AppShell />,
    children: [
      { index: true, element: <OverviewPage /> },
      { path: 'datasets', element: <DatasetsPage /> },
      { path: 'datasets/:datasetId', element: <DatasetDetailPage /> },
      { path: 'models', element: <ModelsPage /> },
      { path: 'models/runs/:runId', element: <ModelRunPage /> },
      { path: 'monitoring', element: <MonitoringPage /> },
      { path: 'monitoring/runs/:runId', element: <MonitoringRunPage /> },
      { path: 'diagnosis', element: <DiagnosisPage /> },
      { path: 'active-learning', element: <ActiveLearningPage /> },
      { path: 'annotation', element: <AnnotationPage /> },
      { path: 'remediation', element: <RemediationPage /> },
      { path: 'experiments', element: <ExperimentsPage /> },
      { path: '*', element: <NotFoundPage /> },
    ],
  },
])

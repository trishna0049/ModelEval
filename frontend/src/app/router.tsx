import { createBrowserRouter } from 'react-router'

import { AppShell } from '@/components/layout/app-shell'
import { ActiveLearningPage } from '@/pages/ActiveLearningPage'
import { AnnotationPage } from '@/pages/AnnotationPage'
import { DatasetsPage } from '@/pages/DatasetsPage'
import { DiagnosisPage } from '@/pages/DiagnosisPage'
import { ExperimentsPage } from '@/pages/ExperimentsPage'
import { ModelsPage } from '@/pages/ModelsPage'
import { MonitoringPage } from '@/pages/MonitoringPage'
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
      { path: 'models', element: <ModelsPage /> },
      { path: 'monitoring', element: <MonitoringPage /> },
      { path: 'diagnosis', element: <DiagnosisPage /> },
      { path: 'active-learning', element: <ActiveLearningPage /> },
      { path: 'annotation', element: <AnnotationPage /> },
      { path: 'remediation', element: <RemediationPage /> },
      { path: 'experiments', element: <ExperimentsPage /> },
      { path: '*', element: <NotFoundPage /> },
    ],
  },
])

import {
  Activity,
  Boxes,
  Database,
  FlaskConical,
  LayoutDashboard,
  Stethoscope,
  Tags,
  Target,
  Wrench,
  type LucideIcon,
} from 'lucide-react'

export interface NavItem {
  title: string
  path: string
  icon: LucideIcon
  description: string
}

export interface NavGroup {
  label: string
  items: NavItem[]
}

/** Single source of truth for sidebar entries, routes and page headings. */
export const NAV_GROUPS: NavGroup[] = [
  {
    label: 'Workspace',
    items: [
      {
        title: 'Overview',
        path: '/',
        icon: LayoutDashboard,
        description: 'Platform status and a summary of your evaluation workspace.',
      },
    ],
  },
  {
    label: 'Assets',
    items: [
      {
        title: 'Datasets',
        path: '/datasets',
        icon: Database,
        description: 'Register and inspect the datasets your models are trained and evaluated on.',
      },
      {
        title: 'Models',
        path: '/models',
        icon: Boxes,
        description: 'Track model versions, their artifacts and evaluation history.',
      },
    ],
  },
  {
    label: 'Reliability',
    items: [
      {
        title: 'Monitoring',
        path: '/monitoring',
        icon: Activity,
        description: 'Observe model performance and data drift over time.',
      },
      {
        title: 'Diagnosis',
        path: '/diagnosis',
        icon: Stethoscope,
        description: 'Identify the root causes of model failures within a defined budget.',
      },
    ],
  },
  {
    label: 'Improvement',
    items: [
      {
        title: 'Active Learning',
        path: '/active-learning',
        icon: Target,
        description: 'Select the most informative samples to label next.',
      },
      {
        title: 'Annotation',
        path: '/annotation',
        icon: Tags,
        description: 'Manage labelling tasks and review annotation quality.',
      },
      {
        title: 'Remediation',
        path: '/remediation',
        icon: Wrench,
        description: 'Apply and validate fixes for diagnosed model failures.',
      },
      {
        title: 'Experiments',
        path: '/experiments',
        icon: FlaskConical,
        description: 'Compare runs and measure the impact of remediation strategies.',
      },
    ],
  },
]

export const NAV_ITEMS: NavItem[] = NAV_GROUPS.flatMap((group) => group.items)

export function findNavItem(pathname: string): NavItem | undefined {
  return NAV_ITEMS.find((item) =>
    item.path === '/' ? pathname === '/' : pathname === item.path || pathname.startsWith(`${item.path}/`),
  )
}

/** Look up a nav item by its exact path; throws on typos so pages fail loudly in development. */
export function getNavItem(path: string): NavItem {
  const item = NAV_ITEMS.find((candidate) => candidate.path === path)
  if (!item) throw new Error(`No navigation item registered for path "${path}".`)
  return item
}

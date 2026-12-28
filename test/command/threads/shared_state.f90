module shared_state                                  ! translated by itself, so its directives have to stand in the interface
  implicit none
  integer, save :: own = 7
  real, allocatable, save :: list(:)
  integer :: pair(2)
  common /both/ pair
  !$omp threadprivate(own, list, /both/)
  type :: total
    integer :: value = 0
  end type total
  !$omp declare reduction(+: total: omp_out%value = omp_out%value + omp_in%value)
end module shared_state

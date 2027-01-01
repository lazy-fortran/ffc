! One process does everything: the module of fortback with this name, for the compilers of the chain, which call nothing of C
module workers
  use buffers, only: buffer
  implicit none
  private
  public :: begin_workers, take_share, give_buffer, end_worker, find_share, take_buffer

  integer :: last_share, shares

contains

  subroutine begin_workers(wanted, share_count, number, count)
    integer, intent(in) :: wanted, share_count
    integer, intent(out) :: number, count
    last_share = 0
    shares = share_count
    number = 0
    count = min(wanted, 1)
  end subroutine begin_workers

  subroutine take_share(i)                           ! 0: none is left
    integer, intent(out) :: i
    i = 0
    if (last_share == shares) return
    last_share = last_share + 1
    i = last_share
  end subroutine take_share

  ! Only for further workers

  subroutine give_buffer(b)
    type(buffer), intent(in) :: b
    if (b%length < 0) stop 1
  end subroutine give_buffer

  subroutine end_worker()
  end subroutine end_worker

  subroutine find_share(worker, i)
    integer, intent(in) :: worker
    integer, intent(out) :: i
    i = min(worker, 0)
  end subroutine find_share

  subroutine take_buffer(worker, b)
    integer, intent(in) :: worker
    type(buffer), intent(inout) :: b
    b%length = worker
  end subroutine take_buffer

end module workers
